"""Step 5: Build & Headless-Verify a Native Godot 4.7 Three-Layer Low-Drag Simulation (`godot_ab_sim/`).

Demonstrates the exact Three-Layer Architecture natively in Godot 4.7 + Jolt Physics:
  - Layer 1 (Sampled Continuous Field): Side B TLS Macro-DAG (`skull_b_tls_cut1px.glb` / `cutaway.glb`)
            + 1.0 m Airborne DEM + Coarse Root-DAG Collision Shell (`skull_b_tls_root.glb`, 26.6k tris)
  - Layer 2 (Tectonic Assemblies): Strict-Manifold Forma Craft (`skull_b_forma_craft.glb`)
            + 29 EXACT Analytical Jolt `BoxShape3D`/`CylinderShape3D` primitives from `skull_b_jolt_colliders.json`
            + Instant 1-key `[H]` Hypothesis Toggle (Full Cave <-> 1-Bit Cutaway + Esmaeili/Bell Geophysics)
  - Layer 3 (Canonical Instanced Archetypes): 3 unique Forma basalt boulder archetypes (30.7 KB total!)
            rendered via 3 `MultiMeshInstance3D` nodes -> 135 TLS-grounded talus boulders in 3 draw calls!
  - Live `source_atom_id` Provenance Raycast + Explorer Headlamp + `1`..`4` `anchors_v2.json` Vista Hotkeys.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
SUB_ROOT = STUDIO_ROOT / "projects" / "Cave_Systems" / "subprojects" / "skull_cave"
FORMA_DIR = SUB_ROOT / "forma_src"
EXP_DIR = SUB_ROOT / "ab_vgm_experiment"
GODOT_DIR = EXP_DIR / "godot_ab_sim"
ASSETS_DIR = GODOT_DIR / "assets"


PROJECT_GODOT = """; Engine configuration file.
config_version=5

[application]
config/name="Skull Cave AB — Three-Layer VGM + Forma + MultiMesh Sim"
run/main_scene="res://main.tscn"
config/features=PackedStringArray("4.7", "Forward Plus")

[display]
window/size/viewport_width=1280
window/size/viewport_height=720

[physics]
3d/physics_engine="Jolt Physics"

[rendering]
lights_and_shadows/directional_shadow/size=2048
anti_aliasing/quality/msaa_3d=2
"""

MAIN_TSCN = """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://cave_sim.gd" id="1_sim"]

[node name="SkullCaveSim" type="Node3D"]
script = ExtResource("1_sim")
"""

CAVE_SIM_GD = r"""extends Node3D

# Three-Layer Skull Cave Native Simulation Controller (Godot 4.7 + Jolt Physics)
# Keys:
#   WASD + Mouse (hold Right-Click) : Explore cave
#   1 / 2 / 3 / 4                   : Jump to anchors_v2.json Vistas I..IV
#   H                               : Toggle Hypothesis (Explorable <-> 1-Bit Cutaway + Geophysics)
#   L                               : Toggle Explorer Headlamp

const ATOM_LABELS := {
	100: "Atom 100 | Layer 1b: OpenTopography CA23_Williams 1.0m Bare-Earth LAZ (401k tris DAG)",
	101: "Atom 101 | Layer 1a: NASA TubeX Riegl VZ-400 0.15m TLS Vault (1.32M tris DAG, Whelley 2021)",
	201: "Atom 201 | Layer 2: Forma Portal Threshold Apron [Analytical Jolt BoxShape3D]",
	202: "Atom 202 | Layer 2: Forma East Perennial Ice Sheet (-31.0m) [Analytical Jolt BoxShape3D]",
	203: "Atom 203 | Layer 2: Forma West Boneless Ice Sheet (-36.2m) [Analytical Jolt BoxShape3D]",
	210: "Atom 210 | Layer 2: Forma Ice Viewing Deck & Handrails [Analytical Jolt Box/Cyl]",
	211: "Atom 211 | Layer 2: Forma Connecting-Pit Staircase [18x Analytical Jolt BoxShape3D]",
	300: "Atom 300 | Layer 3: Canonical Basalt Slab Archetype [MultiMesh, R=29.5x]",
	301: "Atom 301 | Layer 3: Canonical Basalt Columnar Archetype [MultiMesh, R=29.5x]",
	302: "Atom 302 | Layer 3: Canonical Basalt Wedge Archetype [MultiMesh, R=29.5x]",
}

var cam: Camera3D
var headlamp: SpotLight3D
var hud_label: Label
var full_group: Node3D
var cutaway_group: Node3D
var is_cutaway := false
var yaw := 0.0
var pitch := 0.0
var move_speed := 14.0

var stats := {
	"layer1_loaded": false,
	"layer1_root_colliders": 0,
	"layer2_jolt_primitives": 0,
	"layer3_multimesh_nodes": 0,
	"layer3_total_instances": 0,
	"hypothesis_toggle_us": 0.0,
}

# Exact anchors_v2.json vistas in Godot Y-up (x, z, -y)
var vistas := [
	{"name": "I. West Trench & Portal", "pos": Vector3(-58.0, 6.25, 34.0), "tgt": Vector3(8.0, -10.0, -10.5)},
	{"name": "II. Upper Basalt Vault (Riegl TLS)", "pos": Vector3(62.0, -15.05, -17.5), "tgt": Vector3(4.0, -9.8, -11.0)},
	{"name": "III. East Perennial Ice Floor", "pos": Vector3(137.8, -28.45, -6.4), "tgt": Vector3(164.0, -29.0, -6.0)},
	{"name": "IV. Geological Cutaway + Geophysics", "pos": Vector3(86.0, -1.25, 102.0), "tgt": Vector3(86.0, -18.5, -12.0)},
]

func _ready() -> void:
	_setup_environment_and_lights()
	_setup_camera_and_hud()
	_build_three_layers()
	_jump_to_vista(1) # Start inside Upper Basalt Vault looking west toward daylight portal!

	if OS.get_cmdline_user_args().has("--selftest"):
		call_deferred("_run_headless_selftest")

func _setup_environment_and_lights() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.41, 0.53, 0.67)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.35, 0.48, 0.63)
	env.ambient_light_energy = 0.45
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.name = "CaliforniaSun"
	sun.light_color = Color(1.0, 0.94, 0.84)
	sun.light_energy = 2.6
	sun.shadow_enabled = true
	sun.look_at_from_position(Vector3(-160.0, 145.0, 110.0), Vector3(40.0, -10.0, 0.0), Vector3.UP)
	add_child(sun)

	# Local dynamic explorer torches & cave bounce lights (zero baked lightmap bloat!)
	var lights := [
		["PortalDaylight", Vector3(16.0, -11.5, -13.5), Color(0.62, 0.78, 0.94), 6.0, 48.0],
		["UpperLantern1", Vector3(38.0, -13.0, -17.5), Color(1.0, 0.73, 0.43), 4.5, 40.0],
		["UpperLantern2", Vector3(66.0, -13.5, -17.5), Color(1.0, 0.71, 0.39), 4.2, 40.0],
		["EastIceTorch1", Vector3(139.0, -28.8, -4.7), Color(1.0, 0.61, 0.22), 3.6, 22.0],
		["EastIceTorch2", Vector3(151.0, -28.9, -3.6), Color(1.0, 0.61, 0.22), 3.6, 22.0],
		["EastIceColdFill", Vector3(151.0, -27.4, -6.8), Color(0.53, 0.78, 0.90), 2.2, 26.0],
	]
	for spec in lights:
		var pl := OmniLight3D.new()
		pl.name = spec[0]
		pl.position = spec[1]
		pl.light_color = spec[2]
		pl.light_energy = spec[3]
		pl.omni_range = spec[4]
		pl.shadow_enabled = false
		add_child(pl)

func _setup_camera_and_hud() -> void:
	cam = Camera3D.new()
	cam.fov = 62.0
	cam.near = 0.1
	cam.far = 4000.0
	add_child(cam)

	headlamp = SpotLight3D.new()
	headlamp.name = "ExplorerHeadlamp"
	headlamp.light_color = Color(1.0, 0.95, 0.86)
	headlamp.light_energy = 4.0
	headlamp.spot_range = 45.0
	headlamp.spot_angle = 36.0
	headlamp.shadow_enabled = true
	cam.add_child(headlamp)

	var cl := CanvasLayer.new()
	add_child(cl)
	hud_label = Label.new()
	hud_label.position = Vector2(16, 16)
	hud_label.add_theme_font_size_override("font_size", 16)
	hud_label.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0))
	cl.add_child(hud_label)

func _load_glb_runtime(abs_or_res_path: String) -> Node3D:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var global_p := ProjectSettings.globalize_path(abs_or_res_path)
	var err := doc.append_from_file(global_p, state)
	if err != OK:
		push_error("GLTF load failed (%d): %s" % [err, global_p])
		return null
	var root := doc.generate_scene(state)
	return root as Node3D

func _add_trimesh_collision_recursive(node: Node, atom_id: int) -> int:
	var added := 0
	if node is MeshInstance3D and node.mesh != null:
		var sb := StaticBody3D.new()
		sb.set_meta("source_atom_id", atom_id)
		var cs := CollisionShape3D.new()
		var tri_shape: Shape3D = node.mesh.create_trimesh_shape()
		if tri_shape is ConcavePolygonShape3D:
			(tri_shape as ConcavePolygonShape3D).backface_collision = true
		cs.shape = tri_shape
		sb.add_child(cs)
		node.add_child(sb)
		added += 1
	for ch in node.get_children():
		added += _add_trimesh_collision_recursive(ch, atom_id)
	return added

func _extract_first_mesh(node: Node) -> Mesh:
	if node is MeshInstance3D and node.mesh != null:
		return node.mesh
	for ch in node.get_children():
		var m := _extract_first_mesh(ch)
		if m != null:
			return m
	return null

func _build_three_layers() -> void:
	full_group = Node3D.new()
	full_group.name = "Layer1_Explorable"
	add_child(full_group)

	cutaway_group = Node3D.new()
	cutaway_group.name = "Layer1_Cutaway_Hypothesis"
	cutaway_group.visible = false
	add_child(cutaway_group)

	# --- LAYER 1: Sampled Continuous Field (Macro-DAG Cut + Coarse Root-DAG Jolt Collision!) ---
	var tls_vis := _load_glb_runtime("res://assets/skull_b_tls_cut1px.glb")
	if tls_vis:
		full_group.add_child(tls_vis)
		stats["layer1_loaded"] = true
	var surf_vis := _load_glb_runtime("res://assets/skull_b_surface_1m_cut1px.glb")
	if surf_vis:
		full_group.add_child(surf_vis)

	var tls_cut := _load_glb_runtime("res://assets/skull_b_tls_cutaway.glb")
	if tls_cut:
		cutaway_group.add_child(tls_cut)
	var surf_cut := _load_glb_runtime("res://assets/skull_b_surface_1m_cutaway.glb")
	if surf_cut:
		cutaway_group.add_child(surf_cut)
	var geo := _load_glb_runtime("res://assets/skull_v2_geophysics_overlay.glb")
	if geo:
		cutaway_group.add_child(geo)

	# Invisible Coarse Root-DAG Collision Shells (26.6k TLS + 6.8k DEM -> zero high-res triangle physics bloat!)
	var tls_root := _load_glb_runtime("res://assets/skull_b_tls_root.glb")
	if tls_root:
		tls_root.visible = false
		add_child(tls_root)
		stats["layer1_root_colliders"] += _add_trimesh_collision_recursive(tls_root, 101)
	var surf_root := _load_glb_runtime("res://assets/skull_b_surface_1m_root.glb")
	if surf_root:
		surf_root.visible = false
		add_child(surf_root)
		stats["layer1_root_colliders"] += _add_trimesh_collision_recursive(surf_root, 100)

	# --- LAYER 2: Strict-Manifold Forma Craft + Exact Analytical Jolt Primitives ---
	var craft := _load_glb_runtime("res://assets/skull_b_forma_craft.glb")
	if craft:
		add_child(craft)

	var jolt_file := FileAccess.open("res://assets/skull_b_jolt_colliders.json", FileAccess.READ)
	if jolt_file:
		var jdata = JSON.parse_string(jolt_file.get_as_text())
		for col in jdata["colliders"]:
			var sb := StaticBody3D.new()
			sb.name = "Jolt_" + String(col["name"])
			sb.set_meta("source_atom_id", int(col["source_atom_id"]))
			var p = col["pos_godot"]
			sb.position = Vector3(float(p[0]), float(p[1]), float(p[2]))
			var cs := CollisionShape3D.new()
			if col["shape"] == "BoxShape3D":
				var bx := BoxShape3D.new()
				var s = col["size_godot"]
				bx.size = Vector3(float(s[0]), float(s[1]), float(s[2]))
				cs.shape = bx
			elif col["shape"] == "CylinderShape3D":
				var cy := CylinderShape3D.new()
				cy.radius = float(col["radius"])
				cy.height = float(col["height"])
				cs.shape = cy
			sb.add_child(cs)
			add_child(sb)
			stats["layer2_jolt_primitives"] += 1

	# --- LAYER 3: Canonical Instanced Archetypes (3 MultiMesh nodes -> 135 TLS Boulders!) ---
	var inst_file := FileAccess.open("res://assets/skull_b_talus_instances.json", FileAccess.READ)
	if inst_file:
		var idata = JSON.parse_string(inst_file.get_as_text())
		var arch_meshes: Array[Mesh] = []
		var arch_buckets: Array = []
		for a in idata["archetypes"]:
			var an := _load_glb_runtime("res://assets/" + String(a["glb"]))
			arch_meshes.append(_extract_first_mesh(an))
			if an:
				an.queue_free()
			arch_buckets.append([])

		for inst in idata["instances"]:
			arch_buckets[int(inst["archetype_idx"])].append(inst)

		for ai in range(arch_meshes.size()):
			if arch_meshes[ai] == null:
				continue
			var bucket: Array = arch_buckets[ai]
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.mesh = arch_meshes[ai]
			mm.instance_count = bucket.size()
			for k in range(bucket.size()):
				var it = bucket[k]
				var p = it["pos_godot"]
				var r = it["rot_deg_forma"]
				var sc := float(it["scale"])
				var basis := Basis.from_euler(Vector3(deg_to_rad(float(r[0])), deg_to_rad(float(r[2])), deg_to_rad(float(r[1]))))
				basis = basis.scaled(Vector3(sc, sc, sc))
				mm.set_instance_transform(k, Transform3D(basis, Vector3(float(p[0]), float(p[1]), float(p[2]))))
			var mmi := MultiMeshInstance3D.new()
			mmi.name = "Layer3_MultiMesh_%d" % ai
			mmi.multimesh = mm
			add_child(mmi)
			stats["layer3_multimesh_nodes"] += 1
			stats["layer3_total_instances"] += bucket.size()

func _jump_to_vista(idx: int) -> void:
	var v = vistas[clampi(idx, 0, vistas.size() - 1)]
	cam.look_at_from_position(v["pos"], v["tgt"], Vector3.UP)
	var euler := cam.rotation
	pitch = euler.x
	yaw = euler.y

func _toggle_hypothesis() -> void:
	var t0 := Time.get_ticks_usec()
	is_cutaway = !is_cutaway
	full_group.visible = !is_cutaway
	cutaway_group.visible = is_cutaway
	stats["hypothesis_toggle_us"] = float(Time.get_ticks_usec() - t0)

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed:
		match event.keycode:
			KEY_1: _jump_to_vista(0)
			KEY_2: _jump_to_vista(1)
			KEY_3: _jump_to_vista(2)
			KEY_4:
				if not is_cutaway: _toggle_hypothesis()
				_jump_to_vista(3)
			KEY_H: _toggle_hypothesis()
			KEY_L: headlamp.visible = !headlamp.visible
	elif event is InputEventMouseMotion and Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT):
		yaw -= event.relative.x * 0.004
		pitch = clampf(pitch - event.relative.y * 0.004, -1.45, 1.45)
		cam.rotation = Vector3(pitch, yaw, 0.0)

func _physics_process(delta: float) -> void:
	var dir := Vector3.ZERO
	if Input.is_key_pressed(KEY_W): dir -= cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_S): dir += cam.global_transform.basis.z
	if Input.is_key_pressed(KEY_A): dir -= cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_D): dir += cam.global_transform.basis.x
	if Input.is_key_pressed(KEY_E): dir += Vector3.UP
	if Input.is_key_pressed(KEY_Q): dir -= Vector3.UP
	if dir.length_squared() > 0.0001:
		cam.global_position += dir.normalized() * move_speed * delta

	# Live provenance raycast against Jolt physics world
	var space := get_world_3d().direct_space_state
	var origin := cam.global_position
	var target := origin - cam.global_transform.basis.z * 120.0
	var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(origin, target))
	var prov := "Sky / Void"
	if not hit.is_empty():
		var col = hit["collider"]
		var aid := int(col.get_meta("source_atom_id", -1))
		var dist := origin.distance_to(hit["position"])
		prov = "%s (%.1fm)" % [ATOM_LABELS.get(aid, "Atom %d" % aid), dist]
	var mode_str := "1-BIT CUTAWAY + GEOPHYSICS" if is_cutaway else "EXPLORABLE CAVE"
	hud_label.text = "[Skull Cave Side B | %s | %d FPS]\n[1-4] Vistas  [H] Toggle Cutaway  [L] Headlamp  [WASD+RMB] Fly\nProvenance Raycast: %s" % [
		mode_str, Engine.get_frames_per_second(), prov
	]

func _run_headless_selftest() -> void:
	# Wait 3 physics ticks so Jolt broadphase indexes all shapes
	for _i in range(3):
		await get_tree().physics_frame

	_toggle_hypothesis()
	var toggle_us := float(stats["hypothesis_toggle_us"])
	_toggle_hypothesis()

	var space := get_world_3d().direct_space_state
	var probes := [
		["deck_analytical_jolt", Vector3(137.0, -28.0, -6.2), Vector3(137.0, -33.0, -6.2)],
		["east_ice_analytical_jolt", Vector3(149.0, -28.0, -6.4), Vector3(149.0, -34.0, -6.4)],
		["vault_ceiling_root_dag", Vector3(62.0, -15.0, -17.5), Vector3(62.0, 2.0, -17.5)],
		["surface_dem_root_dag", Vector3(-30.0, 25.0, 20.0), Vector3(-30.0, -25.0, 20.0)],
	]
	var ray_results := {}
	for pr in probes:
		var h := space.intersect_ray(PhysicsRayQueryParameters3D.create(pr[1], pr[2]))
		if h.is_empty():
			ray_results[pr[0]] = {"hit": false}
		else:
			var aid := int(h["collider"].get_meta("source_atom_id", -1))
			ray_results[pr[0]] = {
				"hit": true,
				"atom_id": aid,
				"label": ATOM_LABELS.get(aid, "Atom %d" % aid),
				"hit_pos_godot": [snapped(h["position"].x, 0.01), snapped(h["position"].y, 0.01), snapped(h["position"].z, 0.01)],
			}

	# Benchmark 1,000 Jolt raycasts (analytical Layer 2 + coarse Root-DAG Layer 1)
	var t0 := Time.get_ticks_usec()
	var hits_bench := 0
	for k in range(1000):
		var ox := 20.0 + float(k % 100) * 1.2
		var h := space.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(ox, -14.0, -14.0), Vector3(ox, -35.0, -14.0)))
		if not h.is_empty():
			hits_bench += 1
	var us_per_ray := float(Time.get_ticks_usec() - t0) / 1000.0

	var report := {
		"godot_version": Engine.get_version_info()["string"],
		"physics_engine": ProjectSettings.get_setting("physics/3d/physics_engine"),
		"stats": stats,
		"hypothesis_toggle_us": toggle_us,
		"jolt_raycast_1000_us_per_ray": snapped(us_per_ray, 0.01),
		"jolt_raycast_1000_hits": hits_bench,
		"provenance_probes": ray_results,
	}
	var out_f := FileAccess.open("res://godot_selftest_report.json", FileAccess.WRITE)
	out_f.store_string(JSON.stringify(report, "  ") + "\n")
	out_f.close()
	print("[GODOT_SELFTEST_OK] " + JSON.stringify(report))
	get_tree().quit(0)
"""


def main() -> None:
    GODOT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    (GODOT_DIR / "project.godot").write_text(PROJECT_GODOT, encoding="utf-8")
    (GODOT_DIR / "main.tscn").write_text(MAIN_TSCN, encoding="utf-8")
    (GODOT_DIR / "cave_sim.gd").write_text(CAVE_SIM_GD, encoding="utf-8")

    # Symlink (zero disk duplication!) all Side B assets into godot_ab_sim/assets/
    links = [
        EXP_DIR / "skull_b_tls_cut1px.glb",
        EXP_DIR / "skull_b_tls_cutaway.glb",
        EXP_DIR / "skull_b_tls_root.glb",
        EXP_DIR / "skull_b_surface_1m_cut1px.glb",
        EXP_DIR / "skull_b_surface_1m_cutaway.glb",
        EXP_DIR / "skull_b_surface_1m_root.glb",
        EXP_DIR / "skull_b_forma_craft.glb",
        EXP_DIR / "skull_b_jolt_colliders.json",
        EXP_DIR / "skull_b_talus_instances.json",
        EXP_DIR / "arch_basalt_boulder_slab.glb",
        EXP_DIR / "arch_basalt_boulder_columnar.glb",
        EXP_DIR / "arch_basalt_boulder_wedge.glb",
        FORMA_DIR / "skull_v2_geophysics_overlay.glb",
    ]
    for src in links:
        dst = ASSETS_DIR / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

    print(f"[Godot 4.7 Sim Built] {GODOT_DIR} ({len(links)} symlinked Side B assets)")


if __name__ == "__main__":
    main()
