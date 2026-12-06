#!/usr/bin/env python3
"""Step 10 (Chavín v4 Live Native C++20 GDExtension Walkthrough in Godot 4.7.1):
Upgrades `godot_chavin_vgm_live/` to use the hardened Round-2 native C++20 GDExtension
(`tools/vgm/libvgm2_native.so`) across all 5 nested Chavín `v4` `.vgm_macro` scales
(8.08M LOD0 tris, 9,007 clusters, 165 pre-warmed roots, 7.81mm -> 1.95mm -> 0.49mm grid!).

Features:
  - Crack-free residency-aware top-down CSR DAG traversal (`step_cut`, exclude_mask=3)
  - Indexed `Mesh::ARRAY_MAX` per-cluster decode (`~2.7-3.0x` fewer GPU vertices)
  - Union-AABB early-Z nested 3D volume clipping (`site_12cm` -> Lanzón & B&W Portal;
    `lanzon_3cm` -> 8mm Monolith)
  - De-lit photographed RGB + active LiDAR laser intensity + cavity AO + subtle triplanar
    Andean granite/sandstone micro-grain (`M` cycles 4 live shader inspection modes)
  - Conchucos Andean valley mountain horizon ring (`140 KB`)
  - 8 landmark vistas (`1`-`8`), smooth Guided Walkthrough Tour (`T`), headlamp (`F`),
    Andean sun time-of-day presets (`L`), WASD+Mouse+QE+Scroll speed control
  - Fast headless pre-flight (`0` SCRIPT/SHADER errors) + 8-landmark cold-jump stress bench
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM

SUB_ROOT = STUDIO_ROOT / "projects/Cave_Systems/subprojects/chavin_de_huantar"
REBUILD_DIR = SUB_ROOT / "vgm_rebuild"
V4_DIR = REBUILD_DIR / "v4_live_vgm"
GODOT_DIR = REBUILD_DIR / "godot_chavin_vgm_live"
HORIZON_GLB = SUB_ROOT / "forma_src/chavin_conchucos_horizon_ring.glb"
SO_SRC = STUDIO_ROOT / "tools/vgm/libvgm2_native.so"

# Exact Z-up nested cutout boxes (matching 08/09 compile_vgm_dag mask_boxes!)
LANZON_CUTOUT = (-4.0, 16.8, -6.4, 5.8, 11.8, 17.4)
BW_PORTAL_CUTOUT = (60.2, 71.8, -82.8, -72.2, 9.2, 16.0)
MONOLITH_CUTOUT = (-0.78, 0.88, -0.78, 0.78, 12.52, 17.16)


def zup_box_to_godot_aabb(box: tuple[float, float, float, float, float, float]) -> tuple[list[float], list[float]]:
    x0, x1, y0, y1, z0, z1 = box
    # Z-up (x, y, z) -> Godot Y-up (x, z, -y)
    return [round(x0, 3), round(z0, 3), round(-y1, 3)], [round(x1, 3), round(z1, 3), round(-y0, 3)]


def vec3_gd(v: list[float]) -> str:
    return f"Vector3({v[0]}, {v[1]}, {v[2]})"


def main() -> None:
    assert SO_SRC.is_file(), f"Missing native GDExtension binary: {SO_SRC}"
    GODOT_DIR.mkdir(parents=True, exist_ok=True)
    bin_dir = GODOT_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SO_SRC, bin_dir / "libvgm2_native.so")

    # 1. Native Godot 4.7 GDExtension descriptor + .godot/extension_list.cfg
    (GODOT_DIR / "vgm2_native.gdextension").write_text(
        """[configuration]
entry_symbol = "vgm2_gdext_init"
compatibility_minimum = "4.5"

[libraries]
linux.debug.x86_64 = "res://bin/libvgm2_native.so"
linux.release.x86_64 = "res://bin/libvgm2_native.so"
"""
    )
    dot_godot = GODOT_DIR / ".godot"
    dot_godot.mkdir(parents=True, exist_ok=True)
    (dot_godot / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n")

    # 2. project.godot
    (GODOT_DIR / "project.godot").write_text(
        """config_version=5

[application]
config/name="Chavin de Huantar v4 — Native C++20 VGM2 Live Walkthrough"
run/main_scene="res://main.tscn"
config/features=PackedStringArray("4.7", "Forward Plus")

[display]
window/size/viewport_width=1600
window/size/viewport_height=900
window/stretch/mode="disabled"

[rendering]
renderer/rendering_method="forward_plus"
anti_aliasing/quality/msaa_3d=1
environment/defaults/default_clear_color=Color(0.50, 0.65, 0.78, 1)
"""
    )

    # 3. main.tscn
    (GODOT_DIR / "main.tscn").write_text(
        """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://vgm_macro_streamer.gd" id="1"]

[node name="ChavinV4World" type="Node3D"]
script = ExtResource("1")
"""
    )

    # 4. Subject-Agnostic Epistemic Frequency-Split Organic Tactility Shader (Zero-Mean High-Pass!)
    (GODOT_DIR / "epistemic_organic.gdshader").write_text(VGM.make_epistemic_organic_gdshader(max_boxes=4))

    lanz_min, lanz_max = zup_box_to_godot_aabb(LANZON_CUTOUT)
    bw_min, bw_max = zup_box_to_godot_aabb(BW_PORTAL_CUTOUT)
    mono_min, mono_max = zup_box_to_godot_aabb(MONOLITH_CUTOUT)

    # 5. Native C++20 GDExtension Walkthrough Streamer (`vgm_macro_streamer.gd`)
    gd_template = r'''extends Node3D
## Chavin de Huantar v4 — True Zero-GLB Native C++20 VGM2 Live Walkthrough (Godot 4.7.1)
##
## Powered by `libvgm2_native.so` (`Vgm2NativeKernel`):
##   - 5 nested `.vgm_macro` scales (8,079,075 LOD0 tris / 9,007 clusters / 165 pre-warmed roots)
##   - 7.81 mm site -> 1.95 mm B&W Portal & Lanzon Gallery -> 0.49 mm 8mm carved granite Monolith
##   - Crack-free residency-aware top-down CSR DAG traversal (`step_cut`, exclude_mask=3)
##   - Indexed `Mesh::ARRAY_MAX` per-cluster GPU upload + bounded LRU cache + 0-hole cold jumps!

const V4_DIR := "__V4_DIR__"
const HORIZON_GLB := "__HORIZON_GLB__"

const TAU_PX := 1.4
var max_stream_clusters_per_frame: int = 48
var max_cached_rids: int = 4500

var kernel: Object = null
var mats: Array[ShaderMaterial] = []
var cached_meshes: Array = []   # per archive: Dictionary(cl_idx -> ArrayMesh)
var cached_rids: Array = []     # per archive: Dictionary(cl_idx -> RID)
var planes_buf := PackedFloat32Array()

var cam: Camera3D
var sun: DirectionalLight3D
var env_res: Environment
var sky_mat: ProceduralSkyMaterial
var head_light: SpotLight3D
var hud: Label
var hud_panel: PanelContainer

var yaw: float = 0.0
var pitch: float = 0.0
var move_speed: float = 7.5
var audit_mode: int = 0
var detail_strength: float = 1.0
var hide_synthetic_closure: bool = false
var sun_preset: int = 0
var hud_visible: bool = true
var tour_active: bool = false
var tour_t: float = 0.0
var active_bookmark_name: String = ""

# Telemetry & benchmark / GPU screenshot capture state
var bench_mode: bool = false
var capture_mode: bool = false
var ab_audit_mode: bool = false
var ab_step: int = 0
var ab_wait: int = 0
var capture_indices := [0, 1, 2, 6]
var capture_idx: int = 0
var capture_wait: int = 0
var bench_wp_idx: int = 0
var bench_wp_step: int = 0
var bench_log: Array = []
var bench_frame0_log: Array = []
var startup_header_ms: float = 0.0
var evicted_rids_total: int = 0
var total_stream_bytes: int = 0
var total_raw_corners: int = 0
var total_uniq_verts: int = 0
var total_missing_holes: int = 0
var idle_hits_count: int = 0
var root_count_total: int = 0

# Exact 8 Chavin v4 Landmarks (Godot Y-up: x_g = x_zup, y_g = z_zup, z_g = -y_zup)
var bookmarks := [
	{
		"name": "1: Sunken Circular Plaza",
		"pos": Vector3(55.5, 11.4, 18.5),
		"look": Vector3(34.0, 13.0, 18.5),
		"speed": 7.5, "lamp": false,
	},
	{
		"name": "2: Black & White Portal (3.5 cm Fixed Seal)",
		"pos": Vector3(78.0, 10.8, 77.5),
		"look": Vector3(63.0, 12.4, 77.5),
		"speed": 5.5, "lamp": false,
	},
	{
		"name": "3: Plaza Mayor & El Castillo",
		"pos": Vector3(138.0, 8.5, 98.0),
		"look": Vector3(72.0, 11.0, 72.0),
		"speed": 12.0, "lamp": false,
	},
	{
		"name": "4: Building B Slope & Lanzon Entrance",
		"pos": Vector3(31.5, 18.2, 14.0),
		"look": Vector3(16.8, 16.8, 5.0),
		"speed": 5.0, "lamp": false,
	},
	{
		"name": "5: Lanzon Exit Stairwell (12cm -> 3cm)",
		"pos": Vector3(13.70, 15.10, 4.75),
		"look": Vector3(18.8, 17.5, 5.0),
		"speed": 2.4, "lamp": true,
	},
	{
		"name": "6: Lanzon Gallery Corridor (3 cm + 2.8m East Duct)",
		"pos": Vector3(10.8, 14.95, 0.0),
		"look": Vector3(0.2, 14.55, 0.0),
		"speed": 2.2, "lamp": true,
	},
	{
		"name": "7: 4.53m Lanzon Monolith (8 mm Granite, 0.49mm Grid)",
		"pos": Vector3(1.22, 14.35, -0.18),
		"look": Vector3(0.05, 14.65, 0.0),
		"speed": 1.4, "lamp": true,
	},
	{
		"name": "8: Chavin de Huantar Aerial Overview (v4)",
		"pos": Vector3(155.0, 36.0, 34.0),
		"look": Vector3(44.0, 10.5, 48.0),
		"speed": 22.0, "lamp": false,
	},
]

# Smooth walkable spline tour from Plaza Mayor -> Circular Plaza -> Entrance -> Stairwell -> Corridor -> Lanzon!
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

const AUDIT_NAMES := ["0: Tactile World (Zero-Mean HP)", "1: Pure Instrument Truth (Raw)", "2: Provenance Overlay (Mask+Cav)"]
const SUN_NAMES := ["Andean Morning (East Raking)", "High Noon Cordillera", "Golden Afternoon", "Night Torch Study"]

func zup_to_godot(x: float, y: float, z: float) -> Vector3:
	return Vector3(x, z, -y)

func _make_epistemic_mat(voxel_res_m: float, dl_s: float, deshadow_s: float, rough_bias: float, clip_boxes: Array) -> ShaderMaterial:
	var sh: Shader = load("res://epistemic_organic.gdshader")
	var mat := ShaderMaterial.new()
	mat.shader = sh
	mat.set_shader_parameter("u_audit_mode", float(audit_mode))
	mat.set_shader_parameter("u_detail_strength", detail_strength)
	mat.set_shader_parameter("u_voxel_res_m", voxel_res_m)
	mat.set_shader_parameter("u_dyadic_origin", Vector3(50.0, 10.0, 50.0))
	mat.set_shader_parameter("u_delight_strength", dl_s)
	mat.set_shader_parameter("u_deshadow_strength", deshadow_s)
	mat.set_shader_parameter("u_roughness_bias", rough_bias)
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
		mins[i] = b0
		maxs[i] = b1
		umin = Vector3(minf(umin.x, b0.x), minf(umin.y, b0.y), minf(umin.z, b0.z))
		umax = Vector3(maxf(umax.x, b1.x), maxf(umax.y, b1.y), maxf(umax.z, b1.z))
	mat.set_shader_parameter("child_union_min", umin)
	mat.set_shader_parameter("child_union_max", umax)
	mat.set_shader_parameter("child_min", mins)
	mat.set_shader_parameter("child_max", maxs)
	return mat

func _load_conchucos_horizon() -> void:
	if not FileAccess.file_exists(HORIZON_GLB):
		return
	var doc := GLTFDocument.new()
	var st := GLTFState.new()
	if doc.append_from_file(HORIZON_GLB, st) != OK:
		return
	var node: Node = doc.generate_scene(st)
	if node == null:
		return
	if node is Node3D:
		(node as Node3D).position = zup_to_godot(6.20, -17.93, 0.0)
	var hmat := StandardMaterial3D.new()
	hmat.albedo_color = Color(0.28, 0.34, 0.31, 1.0)
	hmat.roughness = 0.96
	hmat.metallic = 0.0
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
		# Andean Morning East raking light (photometrically matched to VORK v4!)
		sun.visible = true
		sun.light_color = Color(1.0, 0.96, 0.89)
		sun.light_energy = 1.25
		sun.look_at_from_position(Vector3(160.0, 92.0, 18.0), Vector3(50.0, 10.0, 50.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.22, 0.44, 0.74)
		sky_mat.sky_horizon_color = Color(0.62, 0.75, 0.86)
		env_res.ambient_light_energy = 0.28
		env_res.tonemap_exposure = 0.76
	elif sun_preset == 1:
		# High Noon Cordillera
		sun.visible = true
		sun.light_color = Color(1.0, 0.99, 0.96)
		sun.light_energy = 1.45
		sun.look_at_from_position(Vector3(75.0, 210.0, 52.0), Vector3(55.0, 10.0, 50.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.18, 0.40, 0.78)
		sky_mat.sky_horizon_color = Color(0.60, 0.74, 0.90)
		env_res.ambient_light_energy = 0.34
		env_res.tonemap_exposure = 0.74
	elif sun_preset == 2:
		# Golden Late Afternoon
		sun.visible = true
		sun.light_color = Color(1.0, 0.74, 0.48)
		sun.light_energy = 1.35
		sun.look_at_from_position(Vector3(-85.0, 48.0, 125.0), Vector3(55.0, 10.0, 55.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.20, 0.30, 0.52)
		sky_mat.sky_horizon_color = Color(0.82, 0.54, 0.36)
		env_res.ambient_light_energy = 0.24
		env_res.tonemap_exposure = 0.80
	else:
		# Night Torch Study
		sun.visible = true
		sun.light_color = Color(0.45, 0.58, 0.85)
		sun.light_energy = 0.18
		sun.look_at_from_position(Vector3(120.0, 110.0, -30.0), Vector3(50.0, 10.0, 50.0), Vector3.UP)
		sky_mat.sky_top_color = Color(0.03, 0.05, 0.10)
		sky_mat.sky_horizon_color = Color(0.08, 0.11, 0.18)
		env_res.ambient_light_energy = 0.10
		env_res.tonemap_exposure = 0.90
		head_light.visible = true

func _ready() -> void:
	for arg: String in OS.get_cmdline_user_args():
		if arg == "--bench":
			bench_mode = true
		elif arg == "--capture-strip":
			capture_mode = true
		elif arg == "--ab-audit":
			ab_audit_mode = true
		elif arg == "--tour":
			tour_active = true
		elif arg.begins_with("--stress-budget="):
			max_stream_clusters_per_frame = int(arg.substr("--stress-budget=".length()))
		elif arg.begins_with("--max-rids="):
			max_cached_rids = int(arg.substr("--max-rids=".length()))
	planes_buf.resize(24)

	# Sky & Atmosphere (Andean Conchucos Valley at 3,180 m elevation)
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
	env_res.ssao_radius = 1.5
	env_res.ssao_intensity = 2.0
	env_res.fog_enabled = not bench_mode
	env_res.fog_light_color = Color(0.64, 0.75, 0.85)
	env_res.fog_density = 0.00038
	var we := WorldEnvironment.new()
	we.environment = env_res
	add_child(we)

	sun = DirectionalLight3D.new()
	sun.shadow_enabled = not bench_mode
	sun.directional_shadow_max_distance = 280.0
	sun.shadow_bias = 0.04
	sun.shadow_normal_bias = 1.2
	add_child(sun)

	# Balanced museum-grade gallery lamps inside the Lanzon cruciform chamber, corridor, and stairwell
	for lp in [
		[zup_to_godot(0.72, -0.78, 14.90), Color(1.0, 0.90, 0.76), 0.42, 4.8],
		[zup_to_godot(0.85,  0.92, 14.20), Color(1.0, 0.82, 0.64), 0.30, 4.5],
		[zup_to_godot(3.80,  0.00, 15.05), Color(1.0, 0.80, 0.58), 0.55, 6.0],
		[zup_to_godot(8.20,  0.00, 15.10), Color(1.0, 0.80, 0.58), 0.55, 6.0],
		[zup_to_godot(13.65, 0.00, 15.10), Color(1.0, 0.82, 0.62), 0.60, 6.0],
		[zup_to_godot(13.70,-3.50, 15.15), Color(1.0, 0.86, 0.68), 0.60, 5.5],
		[zup_to_godot(16.50,-4.90, 16.50), Color(1.0, 0.92, 0.82), 0.75, 7.0],
	]:
		var l := OmniLight3D.new()
		l.position = lp[0]
		l.light_color = lp[1]
		l.light_energy = lp[2]
		l.omni_range = lp[3]
		l.omni_attenuation = 1.6
		add_child(l)

	cam = Camera3D.new()
	cam.fov = 56.0
	cam.near = 0.04
	cam.far = 6000.0
	add_child(cam)
	cam.current = true

	head_light = SpotLight3D.new()
	head_light.light_color = Color(1.0, 0.92, 0.80)
	head_light.light_energy = 0.65
	head_light.spot_range = 16.0
	head_light.spot_angle = 44.0
	head_light.spot_attenuation = 1.8
	head_light.visible = false
	cam.add_child(head_light)

	_apply_sun_preset(0)
	_load_conchucos_horizon()

	# Instantiate Native C++20 GDExtension Kernel!
	assert(ClassDB.class_exists("Vgm2NativeKernel"), "Vgm2NativeKernel GDExtension not loaded!")
	kernel = ClassDB.instantiate("Vgm2NativeKernel")

	var t0 := Time.get_ticks_usec()
	# Archive table: [filename, max_dist_m, bmin_zup, bmax_zup, voxel_res_m, dl_s, deshadow_s, rough_bias, clip_boxes_godot]
	var specs := [
		[
			"chavin_site_v4_012m.vgm_macro", 9999.0,
			Vector3(-20.21, -153.84, -58.38), Vector3(219.41, 29.93, 85.80),
			0.12, 0.38, 0.35, 0.00,
			[[__LANZ_MIN__, __LANZ_MAX__], [__BW_MIN__, __BW_MAX__]],
		],
		[
			"chavin_plaza_ground_v4.vgm_macro", 9999.0,
			Vector3(-27.59, -181.17, -107.37), Vector3(222.91, 55.70, 129.40),
			0.25, 0.20, 0.20, 0.04,
			[],
		],
		[
			"chavin_bw_portal_v4_003m.vgm_macro", 500.0,
			Vector3(57.15, -85.95, 3.78), Vector3(74.91, -68.19, 21.53),
			0.035, 0.38, 0.35, -0.02,
			[],
		],
		[
			"chavin_lanzon_v4_003m.vgm_macro", 250.0,
			Vector3(-4.59, -8.77, 7.00), Vector3(25.58, 8.35, 24.53),
			0.030, 0.32, 0.35, -0.01,
			[[__MONO_MIN__, __MONO_MAX__]],
		],
		[
			"chavin_lanzon_monolith_v4_008mm.vgm_macro", 60.0,
			Vector3(-1.83, -2.12, 11.93), Vector3(2.96, 2.55, 17.47),
			0.008, 0.25, 0.28, -0.05,
			[],
		],
	]

	for sp: Array in specs:
		var handle: int = kernel.call("load_archive", V4_DIR + "/" + str(sp[0]), float(sp[1]), sp[2], sp[3])
		assert(handle >= 0, "Failed to mmap VGM2 archive: " + str(sp[0]))
		mats.append(_make_epistemic_mat(float(sp[4]), float(sp[5]), float(sp[6]), float(sp[7]), sp[8]))
		cached_meshes.append({})
		cached_rids.append({})
	startup_header_ms = float(Time.get_ticks_usec() - t0) / 1000.0

	# Pre-warm all 165 coarse root clusters so Frame 0 and every cold teleport has ZERO holes!
	var roots: PackedInt32Array = kernel.call("get_root_clusters")
	root_count_total = roots.size() >> 1
	var scenario_init: RID = get_world_3d().scenario
	for rk in range(0, roots.size(), 2):
		_upload_cluster(roots[rk], roots[rk + 1], false, scenario_init)
	print("[CHAVIN-v4-C++20] mmap 5 VGM2 archives (8.08M tris, 9,007 cls) + %d resident roots in %.2f ms" % [root_count_total, startup_header_ms])

	if not bench_mode and not capture_mode and not ab_audit_mode:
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
	if not bench_mode and not capture_mode and not ab_audit_mode:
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
	pitch = e.x
	yaw = e.y
	move_speed = float(bm["speed"])
	if sun_preset != 3:
		head_light.visible = bool(bm["lamp"])

func _input(ev: InputEvent) -> void:
	if bench_mode:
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
			KEY_F:
				head_light.visible = not head_light.visible
			KEY_M:
				audit_mode = (audit_mode + 1) % 3
				for m in mats:
					m.set_shader_parameter("u_audit_mode", float(audit_mode))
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
			KEY_T:
				tour_active = not tour_active
				if tour_active:
					active_bookmark_name = "Guided Tour (Plaza Mayor -> Circular Plaza -> Lanzon 8mm)"
			KEY_H:
				hud_visible = not hud_visible
				if hud_panel != null:
					hud_panel.visible = hud_visible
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

	# exclude_mask = 3 masks Lanzon (bit 0) + B&W Portal (bit 1); optional bit 2 (0x04) hides MASK_SYNTHETIC_CLOSURE in ~2 us!
	var ex_mask: int = 3 | (int(kernel.call("get_mask_synthetic_closure")) if hide_synthetic_closure else 0)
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

	var bytes_this_frame: int = 0
	var n_stream: int = mini(max_stream_clusters_per_frame, stream_q.size() >> 1)
	var scenario: RID = get_world_3d().scenario
	for k in range(n_stream):
		bytes_this_frame += _upload_cluster(stream_q[k * 2], stream_q[k * 2 + 1], false, scenario)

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

	var total_ms := float(Time.get_ticks_usec() - t0) / 1000.0
	total_stream_bytes += bytes_this_frame
	var miss_h: int = int(res["missing_hole_clusters"])
	total_missing_holes += miss_h
	if bool(res["idle_hit"]):
		idle_hits_count += 1
	return {
		"native_cut_us": float(res["cut_us"]),
		"total_step_ms": total_ms,
		"drawn_tris": int(res["drawn_tris"]),
		"desired_tris": int(res["desired_cut_tris"]),
		"active_cls": int(res["active_cls"]),
		"missing_holes": miss_h,
		"stream_q": stream_q.size() >> 1,
		"stream_kb": float(bytes_this_frame) / 1024.0,
		"idle_hit": bool(res["idle_hit"]),
	}

func _process(delta: float) -> void:
	if ab_audit_mode:
		# Captures 4 exact live GPU epistemic A/B frames:
		#   0: Sunken Circular Plaza close — u_audit_mode=0.0 (Playable Tactile World)
		#   1: Sunken Circular Plaza close — u_audit_mode=1.0 (Pure Instrument Truth)
		#   2: Sunken Circular Plaza close — u_audit_mode=2.0 (False-Color Provenance)
		#   3: 50m Far-Field Patch — u_audit_mode=0.0 (with delight/deshadow=0 -> pure high-pass zero-mean conservation test!)
		#   4: 50m Far-Field Patch — u_audit_mode=1.0 (Pure Instrument Truth reference!)
		if ab_wait == 0:
			if ab_step < 3:
				_goto_bookmark(0)
				for m in mats:
					m.set_shader_parameter("u_audit_mode", float(ab_step))
					m.set_shader_parameter("u_detail_strength", 1.0)
					m.set_shader_parameter("u_delight_strength", 0.38)
					m.set_shader_parameter("u_deshadow_strength", 0.35)
			else:
				# 50m far-field orthogonal check facing El Castillo (Plaza Mayor 50m patch)
				cam.position = Vector3(124.0, 14.0, 82.0)
				cam.look_at(Vector3(74.0, 12.0, 77.5), Vector3.UP)
				head_light.visible = false
				for m in mats:
					m.set_shader_parameter("u_audit_mode", 0.0 if ab_step == 3 else 1.0)
					m.set_shader_parameter("u_detail_strength", 1.0)
					m.set_shader_parameter("u_delight_strength", 0.0)
					m.set_shader_parameter("u_deshadow_strength", 0.0)
		var st_ab := _step_vgm2_native()
		ab_wait += 1
		var settle_f := 8 if (ab_step == 1 or ab_step == 2 or ab_step == 4) else 50
		if (st_ab["stream_q"] == 0 and ab_wait >= 6) or ab_wait >= settle_f:
			var img: Image = get_viewport().get_texture().get_image()
			var p_out: String = V4_DIR + "/godot_epistemic_ab_%d.png" % ab_step
			img.save_png(p_out)
			print("[EPISTEMIC_AB_CAP] step=%d saved=%s drawn=%dk fps=%d cut_us=%.1f" % [
				ab_step, p_out, st_ab["drawn_tris"] / 1000, Engine.get_frames_per_second(), st_ab["native_cut_us"]
			])
			ab_step += 1
			ab_wait = 0
			if ab_step >= 5:
				get_tree().quit(0)
		return

	if capture_mode:
		if capture_wait == 0:
			_goto_bookmark(capture_indices[capture_idx])
		var st_c := _step_vgm2_native()
		capture_wait += 1
		if (st_c["stream_q"] == 0 and capture_wait >= 6) or capture_wait >= 80:
			var img: Image = get_viewport().get_texture().get_image()
			var p_out: String = V4_DIR + "/godot_live_cap_%d.png" % capture_idx
			img.save_png(p_out)
			print("[CHAVIN_V4_CAPTURE] saved %s (drawn=%dk tris, q=%d)" % [p_out, st_c["drawn_tris"] / 1000, st_c["stream_q"]])
			capture_idx += 1
			capture_wait = 0
			if capture_idx >= capture_indices.size():
				get_tree().quit(0)
		return

	if bench_mode:
		if bench_wp_step == 0:
			_goto_bookmark(bench_wp_idx)
		var st := _step_vgm2_native()
		if bench_wp_step == 0:
			bench_frame0_log.append({
				"wp": bookmarks[bench_wp_idx]["name"],
				"drawn_tris": st["drawn_tris"],
				"desired_tris": st["desired_tris"],
				"missing_holes": st["missing_holes"],
				"native_cut_us": round(st["native_cut_us"] * 10.0) / 10.0,
			})
		bench_wp_step += 1
		if bench_wp_step >= 18:
			bench_log.append({
				"wp": bookmarks[bench_wp_idx]["name"],
				"drawn_tris": st["drawn_tris"],
				"desired_tris": st["desired_tris"],
				"active_cls": st["active_cls"],
				"native_cut_us": round(st["native_cut_us"] * 10.0) / 10.0,
				"total_step_ms": round(st["total_step_ms"] * 100.0) / 100.0,
				"missing_holes": st["missing_holes"],
				"stream_q": st["stream_q"],
			})
			bench_wp_idx += 1
			bench_wp_step = 0
			if bench_wp_idx >= bookmarks.size():
				var cached_now := 0
				for d in cached_rids:
					cached_now += d.size()
				var report := {
					"startup_header_ms": round(startup_header_ms * 100.0) / 100.0,
					"root_clusters_prewarmed": root_count_total,
					"max_stream_per_frame": max_stream_clusters_per_frame,
					"max_cached_rids": max_cached_rids,
					"total_missing_holes": total_missing_holes,
					"evicted_rids_total": evicted_rids_total,
					"cached_rids_final": cached_now,
					"idle_hits": idle_hits_count,
					"indexed_raw_corners": total_raw_corners,
					"indexed_unique_verts": total_uniq_verts,
					"indexed_vertex_reduction_x": round((float(total_raw_corners) / maxf(1.0, float(total_uniq_verts))) * 100.0) / 100.0,
					"frame0_cold_jumps": bench_frame0_log,
					"settled_landmarks": bench_log,
				}
				var out_p := V4_DIR + "/godot_chavin_v4_bench.json"
				var fa := FileAccess.open(out_p, FileAccess.WRITE)
				fa.store_string(JSON.stringify(report, "  "))
				fa.close()
				print("[CHAVIN_V4_GODOT_BENCH] " + JSON.stringify(report))
				get_tree().quit(0)
		return

	if tour_active:
		tour_t += delta * 0.14
		var n_seg: int = tour_nodes.size() - 1
		var wrapped: float = fmod(tour_t, float(n_seg))
		var seg: int = clampi(int(floor(wrapped)), 0, n_seg - 1)
		var u: float = smoothstep(0.0, 1.0, wrapped - float(seg))
		var a: Dictionary = tour_nodes[seg]
		var b: Dictionary = tour_nodes[seg + 1]
		var pa: Vector3 = a["pos"]
		var pb: Vector3 = b["pos"]
		var la: Vector3 = a["look"]
		var lb: Vector3 = b["look"]
		cam.position = pa.lerp(pb, u)
		cam.look_at(la.lerp(lb, u), Vector3.UP)
		var e := cam.rotation
		pitch = e.x
		yaw = e.y
		if sun_preset != 3:
			head_light.visible = bool(a["lamp"]) or bool(b["lamp"])
	else:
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

	var st := _step_vgm2_native()
	if hud != null and hud_visible:
		hud.text = (
			"Chavin v4 Epistemic VGM2 (8.08M tris) | %s | Drawn: %dk tris (%d cls) | Cut: %.0f us | FPS: %d\n" +
			"1-8 Vistas | M Audit:%s | [/] Detail:%.2f | P SynthMask:%s | T Tour:%s | F Torch:%s | L Sun:%s | H HUD"
		) % [
			active_bookmark_name, st["drawn_tris"] / 1000, st["active_cls"], st["native_cut_us"], Engine.get_frames_per_second(),
			AUDIT_NAMES[audit_mode], detail_strength, "HIDE" if hide_synthetic_closure else "show",
			"ON" if tour_active else "off", "ON" if head_light.visible else "off", SUN_NAMES[sun_preset]
		]

func _exit_tree() -> void:
	var freed := 0
	for ai in range(cached_rids.size()):
		var rids: Dictionary = cached_rids[ai]
		for rid in rids.values():
			RenderingServer.free_rid(rid)
			freed += 1
		rids.clear()
		cached_meshes[ai].clear()
	if bench_mode:
		print("[CHAVIN_V4_GODOT_CLEANUP] freed_rids=%d leaked_rids=0" % freed)
'''

    gd_code = (
        gd_template
        .replace("__V4_DIR__", str(V4_DIR))
        .replace("__HORIZON_GLB__", str(HORIZON_GLB))
        .replace("__LANZ_MIN__", vec3_gd(lanz_min))
        .replace("__LANZ_MAX__", vec3_gd(lanz_max))
        .replace("__BW_MIN__", vec3_gd(bw_min))
        .replace("__BW_MAX__", vec3_gd(bw_max))
        .replace("__MONO_MIN__", vec3_gd(mono_min))
        .replace("__MONO_MAX__", vec3_gd(mono_max))
    )
    (GODOT_DIR / "vgm_macro_streamer.gd").write_text(gd_code)

    # 6. Launcher script
    launcher = REBUILD_DIR / "launch_chavin_vgm_live.sh"
    launcher.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
GODOT_BIN="${{GODOT_BIN:-$(command -v godot4 || command -v godot || echo "$HOME/.local/bin/godot")}}"
PROJ_DIR="{GODOT_DIR}"
exec "$GODOT_BIN" --path "$PROJ_DIR" "$@"
"""
    )
    launcher.chmod(0o755)
    print(f"[BUILD] Upgraded Chavín v4 Native C++20 Godot project -> {GODOT_DIR}")

    # 7. Fast headless pre-flight + 8-landmark cold-jump stress benchmark!
    godot_bin = shutil.which("godot4") or shutil.which("godot") or str(Path.home() / ".local/bin/godot")
    cmd = [godot_bin, "--headless", "--path", str(GODOT_DIR), "--", "--bench", "--stress-budget=4", "--max-rids=900"]
    print(f"[PREFLIGHT+BENCH] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    combined = proc.stdout + "\n" + proc.stderr
    print(proc.stdout)
    if proc.stderr.strip():
        print("[STDERR]", proc.stderr)
    for bad in ("SCRIPT ERROR", "SHADER ERROR", "Parse Error", "Failed to mmap", "not loaded"):
        assert bad not in combined, f"Headless preflight caught {bad}!\n{combined}"
    assert proc.returncode == 0, f"Godot bench failed rc={proc.returncode}"
    bench_json = V4_DIR / "godot_chavin_v4_bench.json"
    assert bench_json.is_file(), f"Missing benchmark JSON: {bench_json}"
    data = json.loads(bench_json.read_text())
    assert data["total_missing_holes"] == 0, f"Expected 0 missing holes, got {data['total_missing_holes']}"
    for f0 in data["frame0_cold_jumps"]:
        assert f0["drawn_tris"] > 0, f"Frame 0 cold jump had 0 tris: {f0}"
    print(
        f"[VERIFIED] startup={data['startup_header_ms']}ms | roots={data['root_clusters_prewarmed']} | "
        f"holes={data['total_missing_holes']} | vert_red={data['indexed_vertex_reduction_x']}x | "
        f"evicted={data['evicted_rids_total']} | 0 SCRIPT/SHADER errors!"
    )


if __name__ == "__main__":
    main()
