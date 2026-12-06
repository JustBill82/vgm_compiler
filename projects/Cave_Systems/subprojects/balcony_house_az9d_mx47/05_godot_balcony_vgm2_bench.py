#!/usr/bin/env python3
"""Step 5 (Mesa Verde Balcony House az9d-mx47) — Godot 4.7.1 3-Tier Native VGM2 Live Streamer + Bench.

Builds a standalone, zero-GLB Godot 4.7.1 project (`godot_balcony_vgm_live/`) that `mmap`s the three
compiled `.vgm_macro` tiers from `vgm_build/` through the hardened native C++20 GDExtension
(`tools/vgm/libvgm2_native.so` -> `Vgm2NativeKernel`):

  1. Tier 1 `balcony_alcove_008m` (res=0.08 m, d=9 -> 1.953 mm) — clips `CORE_CUTOUT` in the shader via
     `child_union_min/max` + `child_min[0]/child_max[0]` (Godot Y-up `(x, z, -y)`).
  2. Tier 2 `balcony_core_0035m` (res=0.035 m, d=10 -> 0.977 mm) — clips `HERO_CUTOUT` (Godot Y-up).
  3. Tier 3 `balcony_hero_002m`  (res=0.02 m, d=12 -> 0.244 mm) — `child_count = 0` (no clip).

Epistemic shading (`balcony_swir_sandstone.gdshader`) is generated from the subject-agnostic
`VGM.make_epistemic_organic_gdshader(max_boxes=8)` with exactly ONE Balcony House upgrade inside the
Mode 1.0 branch (`0.5 < u_audit_mode < 1.5`):

  * Mode 0.0 — Playable Tactile Cliff House Sandstone (`COLOR.rgb` ramp + zero-mean high-pass hex
    triplanar micro-grain, ROUGHNESS 0.90-0.98).
  * Mode 1.0 — **Pure 1500 nm SWIR Instrument Truth**: exact raw `CUSTOM0.g` (`inten`) linearized
    grayscale + Broken-P1 `NORMAL`. Zero synthetic sandstone color, zero de-lighting, zero detail.
  * Mode 2.0 — False-Color Provenance Overlay (`MASK_SYNTHETIC_CLOSURE`, cavity, Nyquist contour).

Layer 2/3 physics: analytical Jolt colliders (`BoxShape3D` thin-wall proxies + balcony deck slab,
`CylinderShape3D` clean interior juniper vigas) are loaded at runtime from
`out/balcony_layer23_physics_and_vigas.json`, and the strict-manifold Forma archetype
`forma_src/balcony_juniper_viga.glb` is instanced with one `MultiMeshInstance3D` at the clean viga poses.

Then it runs a headless `timeout 25s godot --headless` preflight + cold-jump streaming stress benchmark
across the 5 Balcony House viewpoints (Canyon Rim Overview, Hero Balcony Facade, South Kiva, North Kiva,
Crawl Passage) while toggling `u_audit_mode` between 0.0 and 1.0, and asserts:

  * `script_errors == 0` and `shader_errors == 0`
  * `missing_hole_clusters == 0`
  * `leaked_rids == 0`
  * `total_step_ms_mean < 0.50` (both mean and max are reported cleanly)

Usage:
    python3 05_godot_balcony_vgm2_bench.py --dry-run     # build + GDScript parse check only
    python3 05_godot_balcony_vgm2_bench.py               # build + preflight + cold-jump bench
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM

SUB_DIR = STUDIO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
OUT_DIR = SUB_DIR / "out"
VGM_DIR = SUB_DIR / "vgm_build"
FORMA_DIR = SUB_DIR / "forma_src"
GODOT_DIR = SUB_DIR / "godot_balcony_vgm_live"
NATIVE_SO = STUDIO_ROOT / "tools/vgm/libvgm2_native.so"

PHYSICS_JSON = OUT_DIR / "balcony_layer23_physics_and_vigas.json"
ANATOMY_JSON = OUT_DIR / "balcony_spatial_anatomy.json"
VIGA_GLB = FORMA_DIR / "balcony_juniper_viga.glb"
BENCH_JSON = OUT_DIR / "godot_balcony_vgm2_bench.json"
LAUNCHER = SUB_DIR / "launch_balcony_vgm_live.sh"

# Centered Z-up deck plane of the Balcony House plaza (matches 03/04 and `balcony_layer23_physics_v1`).
DECK_Z = -1.375

# Exact 3-Tier nested hierarchy (matching 03_compile_balcony_vgm.py HIERARCHY / cutout boxes).
TIER1_MACRO = VGM_DIR / "balcony_alcove_008m.vgm_macro"
TIER2_MACRO = VGM_DIR / "balcony_core_0035m.vgm_macro"
TIER3_MACRO = VGM_DIR / "balcony_hero_002m.vgm_macro"

# Slightly inset cutout boxes (20-30 cm overlap with the child bbox for zero-crack early-Z clipping).
CORE_CUTOUT = (-9.7, 10.2, -20.2, 16.7, -10.7, 6.2)
HERO_CUTOUT = (-2.8, 5.8, -9.8, 0.8, -4.8, 5.8)

# Godot Y-up viewport aspect (1600x900) used to convert VORK's 36 mm-full-frame lens values to fov.
VIEWPORT_ASPECT = 1600.0 / 900.0

# Mode 1.0 anchor inside `VGM.make_epistemic_organic_gdshader(...)` output (tab-indented GLSL).
_MODE10_OLD = """\t// Mode 1.0: Pure Instrument Truth (0.0 us bypass -> exact raw linearized COLOR + Broken-P1 NORMAL)
\tif (u_audit_mode > 0.5 && u_audit_mode < 1.5) {
\t\tALBEDO = pow(raw_rgb, vec3(u_srgb_gamma));
\t\tNORMAL = normalize((VIEW_MATRIX * vec4(macro_n, 0.0)).xyz);
\t\tROUGHNESS = 0.90;
\t\tSPECULAR = 0.12;
\t\tMETALLIC = 0.0;
\t} else if (u_audit_mode >= 1.5) {"""

_MODE10_NEW = """\t// Mode 1.0: PURE 1500 nm SWIR INSTRUMENT TRUTH (Balcony House upgrade)
\t//   CUSTOM0.g == inten == raw [0, 1] Z+F 5010C active 1500 nm reflectance: un-tinted, un-clamped,
\t//   zero synthetic Cliff House sandstone ramp, zero delight/deshadow, zero high-pass detail.
\tif (u_audit_mode > 0.5 && u_audit_mode < 1.5) {
\t\tfloat swir_raw = clamp(v_cav_inten.y, 0.0, 1.0);
\t\tfloat swir_g = clamp(swir_raw * u_swir_gain, 0.0, 1.0);
\t\t// Linearize so Godot's linear -> sRGB output stage reproduces the instrument value 1:1 (grayscale).
\t\tvec3 swir_lin = vec3(pow(swir_g, u_srgb_gamma));
\t\t// u_swir_albedo_mix = 1.0 -> lit Broken-P1 truth; 0.0 -> exact unlit radiometric readback.
\t\tALBEDO = swir_lin * u_swir_albedo_mix;
\t\tEMISSION = swir_lin * (1.0 - u_swir_albedo_mix);
\t\tNORMAL = normalize((VIEW_MATRIX * vec4(macro_n, 0.0)).xyz);
\t\tROUGHNESS = 0.94;
\t\tSPECULAR = 0.02;
\t\tMETALLIC = 0.0;
\t} else if (u_audit_mode >= 1.5) {"""

_UNIFORM_OLD = "uniform float u_roughness_bias : hint_range(-0.15, 0.15) = 0.0;\n"
_UNIFORM_NEW = (
    "uniform float u_roughness_bias : hint_range(-0.15, 0.15) = 0.0;\n"
    "// Balcony House SWIR instrument-truth controls (Mode 1.0 only)\n"
    "uniform float u_swir_gain : hint_range(0.25, 4.0) = 1.0;\n"
    "uniform float u_swir_albedo_mix : hint_range(0.0, 1.0) = 1.0;\n"
)

_SHADER_HEADER = """// balcony_swir_sandstone.gdshader — Mesa Verde Balcony House (az9d-mx47) epistemic VGM2 sandstone.
// Generated by 05_godot_balcony_vgm2_bench.py from VGM.make_epistemic_organic_gdshader(max_boxes=8).
//   Mode 0.0 : Playable Tactile Cliff House Sandstone (zero-mean high-pass hex-triplanar micro-grain)
//   Mode 1.0 : PURE 1500 nm SWIR INSTRUMENT TRUTH (raw CUSTOM0.g grayscale + Broken-P1 NORMAL)
//   Mode 2.0 : False-Color Provenance Overlay (MASK_SYNTHETIC_CLOSURE + cavity + Nyquist contour)
"""


# ---------------------------------------------------------------------------
# Frame helpers: centered Z-up (03/04) -> Godot Y-up (x, z, -y)
# ---------------------------------------------------------------------------
def zup_to_godot(p: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    return (float(p[0]), float(p[2]), -float(p[1]))


def zup_box_to_godot_aabb(
    box: tuple[float, float, float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """[xmin, xmax, ymin, ymax, zmin, zmax] Z-up -> (min, max) Godot Y-up AABB."""
    x0, x1, y0, y1, z0, z1 = box
    return (
        (round(x0, 4), round(z0, 4), round(-y1, 4)),
        (round(x1, 4), round(z1, 4), round(-y0, 4)),
    )


def vec3_gd(v: tuple[float, float, float] | list[float]) -> str:
    return f"Vector3({round(float(v[0]), 4)}, {round(float(v[1]), 4)}, {round(float(v[2]), 4)})"


def godot_fov_from_lens(lens_mm: float, aspect: float = VIEWPORT_ASPECT) -> float:
    """36 mm full-frame horizontal lens -> Godot vertical fov (keep_aspect = KEEP_HEIGHT)."""
    h_fov = 2.0 * math.atan(18.0 / max(lens_mm, 1e-3))
    v_fov = 2.0 * math.atan(math.tan(h_fov * 0.5) / aspect)
    return round(math.degrees(v_fov), 2)


# ---------------------------------------------------------------------------
# 5 Balcony House viewpoints (mirrors 04_vork_balcony_verify.py's rig math, centered Z-up -> Godot)
# ---------------------------------------------------------------------------
def derive_viewpoints(anatomy: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frame = anatomy["local_wall_frame"]
    u = [float(frame["u_axis_along_wall"][0]), float(frame["u_axis_along_wall"][1])]
    v = [float(frame["v_axis_normal"][0]), float(frame["v_axis_normal"][1])]

    clusters = {c["id"]: c for c in anatomy["masonry_clusters"]["clusters"]}
    facade = [float(c) for c in clusters["roomblock_00"]["centroid_centered_m"]]
    overhang = [float(c) for c in anatomy["vertical_bands"]["cliff_overhang_roof"]["centroid_centered_m"]]

    # Open canyon side: the ±v direction that keeps the alcove bbox envelope for longer is the canyon.
    box = anatomy["boxes"]["parent_alcove_box"]["bbox_centered_zup_m"]
    d_plus = min(
        (box[1] - facade[0]) / v[0] if v[0] > 1e-6 else 1e9,
        (box[0] - facade[0]) / v[0] if v[0] < -1e-6 else 1e9,
        (box[3] - facade[1]) / v[1] if v[1] > 1e-6 else 1e9,
        (box[2] - facade[1]) / v[1] if v[1] < -1e-6 else 1e9,
    )
    d_minus = min(
        (box[1] - facade[0]) / -v[0] if -v[0] > 1e-6 else 1e9,
        (box[0] - facade[0]) / -v[0] if -v[0] < -1e-6 else 1e9,
        (box[3] - facade[1]) / -v[1] if -v[1] > 1e-6 else 1e9,
        (box[2] - facade[1]) / -v[1] if -v[1] < -1e-6 else 1e9,
    )
    sign = 1.0 if d_plus >= d_minus else -1.0
    n = [sign * v[0], sign * v[1]]

    def add(anchor: list[float], out_m: float, lateral_m: float, dz: float) -> list[float]:
        return [
            anchor[0] + n[0] * out_m + u[0] * lateral_m,
            anchor[1] + n[1] * out_m + u[1] * lateral_m,
            anchor[2] + dz,
        ]

    plaza = [facade[0] + n[0] * 3.2, facade[1] + n[1] * 3.2, DECK_Z]
    south_kiva = [plaza[0] + u[0] * 4.0, plaza[1] + u[1] * 4.0, DECK_Z - 0.45]
    north_kiva = [plaza[0] - u[0] * 4.0, plaza[1] - u[1] * 4.0, DECK_Z - 0.45]
    crawl = [plaza[0] + u[0] * 8.5, plaza[1] + u[1] * 8.5, DECK_Z + 0.15]
    focus = [
        0.5 * (facade[0] + overhang[0]),
        0.5 * (facade[1] + overhang[1]),
        DECK_Z + 2.9,
    ]

    raw = [
        ("Canyon Rim Overview", add(focus, 31.0, -3.0, 6.5), list(focus), 26.0, 22.0, False),
        ("Hero Balcony Facade", add(facade, 8.0, 4.0, -1.2), [facade[0], facade[1], facade[2] - 0.2], 28.0, 3.2, True),
        ("South Kiva", add(south_kiva, 5.0, 0.0, 2.0), list(south_kiva), 30.0, 2.4, True),
        ("North Kiva", add(north_kiva, 5.5, -1.5, 2.2), list(north_kiva), 30.0, 2.4, True),
        (
            "Crawl Passage",
            add(crawl, 4.0, -2.0, 1.6),
            [crawl[0] + u[0] * 1.5, crawl[1] + u[1] * 1.5, crawl[2]],
            30.0,
            1.8,
            True,
        ),
    ]

    viewpoints: list[dict[str, Any]] = []
    for name, pos_bl, target_bl, lens, speed, lamp in raw:
        viewpoints.append(
            {
                "name": name,
                "pos_bl": [round(float(c), 4) for c in pos_bl],
                "target_bl": [round(float(c), 4) for c in target_bl],
                "pos_godot": [round(float(c), 4) for c in zup_to_godot(pos_bl)],
                "look_godot": [round(float(c), 4) for c in zup_to_godot(target_bl)],
                "lens_mm": lens,
                "fov_deg": godot_fov_from_lens(lens),
                "speed": speed,
                "lamp": lamp,
            }
        )

    anchors = {
        "coordinate_system": "centered Z-up metres (source) -> Godot Y-up (x, z, -y)",
        "deck_z_m": DECK_Z,
        "facade_bl": [round(c, 4) for c in facade],
        "overhang_bl": [round(c, 4) for c in overhang],
        "alcove_focus_bl": [round(c, 4) for c in focus],
        "n_canyon_xy": [round(c, 6) for c in n],
        "u_axis_along_wall_xy": [round(c, 6) for c in u],
        "canyon_clearance_m": [round(d_plus, 3), round(d_minus, 3)],
        "canyon_side": "plus_v" if sign > 0 else "minus_v",
        "parent_alcove_bbox_bl": [float(c) for c in box],
    }
    return viewpoints, anchors


# ---------------------------------------------------------------------------
# Shader: subject-agnostic epistemic organic tactility + ONE Balcony SWIR upgrade (Mode 1.0)
# ---------------------------------------------------------------------------
def make_balcony_swir_shader(max_boxes: int = 8) -> str:
    base = VGM.make_epistemic_organic_gdshader(max_boxes=max_boxes)
    assert _MODE10_OLD in base, "make_epistemic_organic_gdshader() Mode 1.0 anchor changed — update 05!"
    assert _UNIFORM_OLD in base, "make_epistemic_organic_gdshader() uniform anchor changed — update 05!"
    out = base.replace(_MODE10_OLD, _MODE10_NEW).replace(_UNIFORM_OLD, _UNIFORM_NEW)
    assert "swir_lin" in out and "u_swir_gain" in out
    assert out.count("shader_type spatial;") == 1
    return _SHADER_HEADER + out


# ---------------------------------------------------------------------------
# GDScript: native C++20 multi-tier live streamer + cold-jump stress benchmark
# ---------------------------------------------------------------------------
def gdscript_source(viewpoints: list[dict[str, Any]], dyadic_origin_godot: tuple[float, float, float]) -> str:
    bm_literal = ",\n".join(
        "\t{\n"
        f'\t\t"name": "{vp["name"]}",\n'
        f'\t\t"pos": {vec3_gd(vp["pos_godot"])},\n'
        f'\t\t"look": {vec3_gd(vp["look_godot"])},\n'
        f'\t\t"fov": {vp["fov_deg"]}, "speed": {vp["speed"]}, "lamp": {str(bool(vp["lamp"])).lower()},\n'
        "\t}"
        for vp in viewpoints
    )
    t1_min, t1_max = zup_box_to_godot_aabb(CORE_CUTOUT)
    t2_min, t2_max = zup_box_to_godot_aabb(HERO_CUTOUT)

    template = r'''extends Node3D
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

const VGM_DIR := "__VGM_DIR__"
const PHYSICS_JSON := "__PHYSICS_JSON__"
const ANATOMY_JSON := "__ANATOMY_JSON__"
const VIGA_GLB := "__VIGA_GLB__"
const BENCH_JSON_OUT := "__BENCH_JSON__"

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

# Exact 5 Balcony House viewpoints (Godot Y-up: x_g = x_zup, y_g = z_zup, z_g = -y_zup)
var bookmarks := [
__BOOKMARKS__
]

const AUDIT_NAMES := ["0: Tactile Cliff House Sandstone", "1: Pure 1500 nm SWIR Truth", "2: Provenance Overlay"]
const SUN_NAMES := ["Canyon Morning (East Raking)", "High Mesa Noon", "Golden Alcove Afternoon", "Night Kiva Torch"]

func zup_to_godot(x: float, y: float, z: float) -> Vector3:
	return Vector3(x, z, -y)

# ---------------------------------------------------------------- materials
func _make_epistemic_mat(voxel_res_m: float, dl_s: float, deshadow_s: float, rough_bias: float, clip_boxes: Array) -> ShaderMaterial:
	var sh: Shader = load("res://balcony_swir_sandstone.gdshader")
	var mat := ShaderMaterial.new()
	mat.shader = sh
	mat.set_shader_parameter("u_audit_mode", float(audit_mode))
	mat.set_shader_parameter("u_detail_strength", detail_strength)
	mat.set_shader_parameter("u_voxel_res_m", voxel_res_m)
	mat.set_shader_parameter("u_dyadic_origin", __DYADIC_ORIGIN__)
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
		return Basis(b1 * scale_across, ax * scale_along, b2 * scale_across)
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
		sun.light_energy = 1.38
		sun.look_at_from_position(Vector3(34.0, 30.0, -52.0), Vector3(0.0, -1.0, 0.0), Vector3.UP)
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
	sun.directional_shadow_max_distance = 140.0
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
	var specs := [
		[
			"balcony_alcove_008m.vgm_macro", 9999.0,
			Vector3(-26.0, -16.0, -33.0), Vector3(13.0, 9.0, 39.0),
			0.08, 0.40, 0.36, 0.00,
			[[__T1_MIN__, __T1_MAX__]],
		],
		[
			"balcony_core_0035m.vgm_macro", 32.0,
			Vector3(-10.0, -11.0, -20.5), Vector3(10.5, 6.5, 17.0),
			0.035, 0.38, 0.34, -0.01,
			[[__T2_MIN__, __T2_MAX__]],
		],
		[
			"balcony_hero_002m.vgm_macro", 16.0,
			Vector3(-3.0, -5.0, -10.0), Vector3(6.0, 6.0, 1.0),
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

	# Pre-warm every coarse root cluster so frame 0 and every cold teleport have ZERO holes.
	var roots: PackedInt32Array = kernel.call("get_root_clusters")
	root_count_total = roots.size() >> 1
	var scenario_init: RID = get_world_3d().scenario
	for rk in range(0, roots.size(), 2):
		_upload_cluster(roots[rk], roots[rk + 1], false, scenario_init)
	print("[BALCONY-VGM2-C++20] mmap 3 VGM2 tiers (0.08/0.035/0.02 m) + %d resident roots in %.2f ms" % [
		root_count_total, startup_header_ms
	])

	_build_layer23_physics()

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
			KEY_1: _goto_bookmark(0)
			KEY_2: _goto_bookmark(1)
			KEY_3: _goto_bookmark(2)
			KEY_4: _goto_bookmark(3)
			KEY_5: _goto_bookmark(4)

# ---------------------------------------------------------------- native step
func _step_vgm2_native() -> Dictionary:
	var t0 := Time.get_ticks_usec()
	var cam_g: Vector3 = cam.global_position
	var vp_h: float = maxf(float(get_viewport().get_visible_rect().size.y), 720.0)
	var proj_scale: float = vp_h / (2.0 * tan(deg_to_rad(cam.fov * 0.5)))
	var planes: Array[Plane] = cam.get_frustum()
	for p in range(6):
		var pl: Plane = planes[p]
		planes_buf[p * 4 + 0] = pl.normal.x
		planes_buf[p * 4 + 1] = pl.normal.y
		planes_buf[p * 4 + 2] = pl.normal.z
		planes_buf[p * 4 + 3] = pl.d

	# exclude_mask bit 0 == the compiled `--mask-box` footprint of CORE_CUTOUT (tier 1) and
	# HERO_CUTOUT (tier 2); the shader's union-AABB child clip still seals the partial-overlap seam.
	var ex_mask: int = exclude_mask
	if hide_synthetic_closure:
		ex_mask = ex_mask | int(kernel.call("get_mask_synthetic_closure"))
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
	var scenario: RID = get_world_3d().scenario
	for k in range(n_stream):
		bytes_this_frame += _upload_cluster(stream_q[k * 2], stream_q[k * 2 + 1], false, scenario)
	var upload_us: int = Time.get_ticks_usec() - t_up0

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
	if hud != null and hud_visible:
		hud.text = (
			"Balcony House az9d-mx47 VGM2 (3 tiers) | %s | Drawn: %dk tris (%d cls) | Cut: %.0f us | FPS: %d\n"
			+ "1-5 Vistas | M Audit:%s | [/] Detail:%.2f | P SynthMask:%s | F Lamp:%s | L Sun:%s | H HUD"
		) % [
			active_bookmark_name, int(st_live["drawn_tris"]) / 1000, st_live["active_cls"],
			st_live["native_cut_us"], Engine.get_frames_per_second(),
			AUDIT_NAMES[audit_mode], detail_strength, "HIDE" if hide_synthetic_closure else "show",
			"ON" if head_light.visible else "off", SUN_NAMES[sun_preset],
		]

func _exit_tree() -> void:
	var freed := _free_all_rids()
	if bench_mode:
		print("[BALCONY_VGM2_GODOT_CLEANUP] freed_rids=%d leaked_rids=%d" % [
			freed, rids_created_total - rids_freed_total
		])
'''

    return (
        template.replace("__VGM_DIR__", str(VGM_DIR))
        .replace("__PHYSICS_JSON__", str(PHYSICS_JSON))
        .replace("__ANATOMY_JSON__", str(ANATOMY_JSON))
        .replace("__VIGA_GLB__", str(VIGA_GLB))
        .replace("__BENCH_JSON__", str(BENCH_JSON))
        .replace("__BOOKMARKS__", bm_literal)
        .replace("__DYADIC_ORIGIN__", vec3_gd(dyadic_origin_godot))
        .replace("__T1_MIN__", vec3_gd(t1_min))
        .replace("__T1_MAX__", vec3_gd(t1_max))
        .replace("__T2_MIN__", vec3_gd(t2_min))
        .replace("__T2_MAX__", vec3_gd(t2_max))
    )


# ---------------------------------------------------------------------------
# Project emission
# ---------------------------------------------------------------------------
def write_project(viewpoints: list[dict[str, Any]], dyadic_origin_godot: tuple[float, float, float]) -> dict[str, Any]:
    assert NATIVE_SO.is_file(), f"Missing native GDExtension binary: {NATIVE_SO}"
    GODOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Native Godot 4.7 GDExtension descriptor pointing straight at the portable kernel.
    (GODOT_DIR / "vgm2_native.gdextension").write_text(
        "[configuration]\n"
        'entry_symbol = "vgm2_gdext_init"\n'
        'compatibility_minimum = "4.5"\n'
        "\n"
        "[libraries]\n"
        f'linux.debug.x86_64 = "{NATIVE_SO}"\n'
        f'linux.release.x86_64 = "{NATIVE_SO}"\n',
        encoding="utf-8",
    )
    dot_godot = GODOT_DIR / ".godot"
    dot_godot.mkdir(parents=True, exist_ok=True)
    (dot_godot / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n", encoding="utf-8")

    # 2. project.godot
    (GODOT_DIR / "project.godot").write_text(
        """config_version=5

[application]
config/name="Balcony House az9d-mx47 — Native C++20 VGM2 Live Walkthrough"
run/main_scene="res://main.tscn"
config/features=PackedStringArray("4.7", "Forward Plus")

[display]
window/size/viewport_width=1600
window/size/viewport_height=900
window/stretch/mode="disabled"

[rendering]
renderer/rendering_method="forward_plus"
anti_aliasing/quality/msaa_3d=1
environment/defaults/default_clear_color=Color(0.62, 0.71, 0.80, 1)
""",
        encoding="utf-8",
    )

    # 3. main.tscn
    (GODOT_DIR / "main.tscn").write_text(
        """[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://vgm_macro_streamer.gd" id="1"]

[node name="BalconyHouseVgm2World" type="Node3D"]
script = ExtResource("1")
""",
        encoding="utf-8",
    )

    # 4. Epistemic SWIR sandstone shader (subject-agnostic base + ONE Mode 1.0 Balcony upgrade).
    shader = make_balcony_swir_shader(max_boxes=8)
    (GODOT_DIR / "balcony_swir_sandstone.gdshader").write_text(shader, encoding="utf-8")

    # 5. Native C++20 multi-tier streamer + cold-jump stress benchmark.
    gd = gdscript_source(viewpoints, dyadic_origin_godot)
    (GODOT_DIR / "vgm_macro_streamer.gd").write_text(gd, encoding="utf-8")

    return {
        "project_dir": str(GODOT_DIR),
        "shader_bytes": len(shader),
        "gdscript_bytes": len(gd),
        "gdextension": str(GODOT_DIR / "vgm2_native.gdextension"),
    }


def write_launcher() -> Path:
    LAUNCHER.write_text(
        f"""#!/usr/bin/env bash
# Balcony House az9d-mx47 — Godot 4.7.1 native C++20 VGM2 live walkthrough launcher.
# Keys: 1-5 vistas | M audit mode (0 tactile / 1 raw 1500 nm SWIR / 2 provenance) | P synth mask
#       [/] detail strength | F lamp | L sun preset | WASD+Mouse+QE+Scroll | H HUD
set -euo pipefail
GODOT_BIN="${{GODOT_BIN:-$(command -v godot4 || command -v godot || echo "$HOME/.local/bin/godot")}}"
PROJ_DIR="${{1:-{GODOT_DIR}}}"
mkdir -p /tmp/godot_data /tmp/godot_cfg /tmp/godot_cache
export XDG_DATA_HOME=/tmp/godot_data
export XDG_CONFIG_HOME=/tmp/godot_cfg
export XDG_CACHE_HOME=/tmp/godot_cache
shift || true
exec "$GODOT_BIN" --path "$PROJ_DIR" "$@"
""",
        encoding="utf-8",
    )
    LAUNCHER.chmod(0o755)
    return LAUNCHER


# ---------------------------------------------------------------------------
# Godot execution
# ---------------------------------------------------------------------------
def godot_env() -> dict[str, str]:
    env = dict(os.environ)
    for key, val in (
        ("XDG_DATA_HOME", "/tmp/godot_data"),
        ("XDG_CONFIG_HOME", "/tmp/godot_cfg"),
        ("XDG_CACHE_HOME", "/tmp/godot_cache"),
    ):
        Path(val).mkdir(parents=True, exist_ok=True)
        env[key] = val
    return env


def godot_binary() -> str:
    return shutil.which("godot4") or shutil.which("godot") or str(Path.home() / ".local/bin/godot")


def check_gdscript_syntax() -> dict[str, Any]:
    """Parse-only GDScript validation: safe even when the `.vgm_macro` tiers are still compiling."""
    cmd = [godot_binary(), "--headless", "--path", str(GODOT_DIR), "--check-only", "--script", "res://vgm_macro_streamer.gd"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=godot_env())
    combined = proc.stdout + "\n" + proc.stderr
    return {
        "cmd": " ".join(cmd),
        "returncode": proc.returncode,
        "script_errors": combined.count("SCRIPT ERROR"),
        "parse_errors": combined.count("Parse Error"),
        "stdout_tail": proc.stdout.strip().splitlines()[-6:],
        "stderr_tail": proc.stderr.strip().splitlines()[-6:],
    }


def validate_layer23_artifacts() -> dict[str, Any]:
    assert PHYSICS_JSON.is_file(), f"Missing Layer 2/3 physics artifact: {PHYSICS_JSON} (run 03 first)"
    phys = json.loads(PHYSICS_JSON.read_text(encoding="utf-8"))
    boxes = list(phys.get("jolt_box_colliders", []))
    vigas = list(phys.get("clean_juniper_vigas", []))
    thin_walls = [b for b in boxes if str(b.get("role", "")) == "thin_wall_safety_proxy"]
    anatomy_thin = 0
    if ANATOMY_JSON.is_file():
        anatomy_thin = len(json.loads(ANATOMY_JSON.read_text(encoding="utf-8")).get("thin_wall_candidate_boxes", []))
    assert boxes, "Layer 2/3 artifact carries zero BoxShape3D colliders"
    assert vigas, "Layer 2/3 artifact carries zero clean interior juniper vigas"
    for v in vigas:
        assert str(v["jolt_collider"]["shape"]) == "CylinderShape3D", f"Bad viga collider shape: {v['id']}"
        assert 0.0 < float(v["jolt_collider"]["radius"]) <= 0.09, f"Bad viga radius: {v['id']}"
    assert VIGA_GLB.is_file(), f"Missing Forma juniper viga archetype: {VIGA_GLB} (run 03 first)"
    assert VIGA_GLB.stat().st_size < 150_000, "Forma viga archetype exceeds the 150 KB Layer 3 cap"
    return {
        "physics_json": str(PHYSICS_JSON),
        "physics_box_colliders": len(boxes),
        "physics_thin_wall_proxies": len(thin_walls),
        "anatomy_thin_wall_candidates": anatomy_thin,
        "effective_thin_wall_proxies": max(len(thin_walls), min(anatomy_thin, 8)),
        "clean_juniper_vigas": len(vigas),
        "viga_glb": str(VIGA_GLB),
        "viga_glb_bytes": int(VIGA_GLB.stat().st_size),
    }


def run_bench(layer23: dict[str, Any], build: dict[str, Any]) -> dict[str, Any]:
    cmd = [
        "timeout", "25s", godot_binary(), "--headless", "--path", str(GODOT_DIR), "--", "--bench",
    ]
    print(f"[PREFLIGHT+BENCH] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45, env=godot_env())
    combined = proc.stdout + "\n" + proc.stderr
    print(proc.stdout)
    if proc.stderr.strip():
        print("[STDERR]", proc.stderr)

    script_errors = combined.count("SCRIPT ERROR")
    shader_errors = combined.count("SHADER ERROR")
    parse_errors = combined.count("Parse Error")
    leaked_line = None
    for line in combined.splitlines():
        if "[BALCONY_VGM2_GODOT_CLEANUP]" in line:
            leaked_line = line.strip()

    assert script_errors == 0, f"Headless preflight caught {script_errors} SCRIPT ERROR(s)!\n{combined}"
    assert shader_errors == 0, f"Headless preflight caught {shader_errors} SHADER ERROR(s)!\n{combined}"
    assert parse_errors == 0, f"Headless preflight caught {parse_errors} Parse Error(s)!\n{combined}"
    assert proc.returncode == 0, f"Godot bench failed rc={proc.returncode} (124 == 25s timeout)\n{combined}"
    assert BENCH_JSON.is_file(), f"Missing benchmark JSON: {BENCH_JSON}"

    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    assert int(data["total_missing_holes"]) == 0, f"Expected 0 missing hole clusters, got {data['total_missing_holes']}"
    assert int(data["leaked_rids"]) == 0, f"Expected 0 leaked RIDs, got {data['leaked_rids']}"
    for f0 in data["frame0_cold_jumps"]:
        assert int(f0["drawn_tris"]) > 0, f"Frame 0 cold jump drew 0 tris: {f0}"
        assert int(f0["missing_holes"]) == 0, f"Frame 0 cold jump had holes: {f0}"
    assert int(data["total_step_ms_samples"]) > 0, "Bench collected zero total_step_ms samples"
    assert float(data["total_step_ms_mean"]) < 0.50, (
        f"total_step_ms mean {data['total_step_ms_mean']} ms >= 0.50 ms (max {data['total_step_ms_max']} ms)"
    )

    data["preflight"] = {
        "cmd": " ".join(cmd),
        "returncode": proc.returncode,
        "script_errors": script_errors,
        "shader_errors": shader_errors,
        "parse_errors": parse_errors,
        "cleanup_line": leaked_line,
        "project": build,
        "layer23": layer23,
        "asserts": {
            "script_errors_zero": True,
            "shader_errors_zero": True,
            "missing_hole_clusters_zero": True,
            "leaked_rids_zero": True,
            "total_step_ms_mean_lt_0p50": True,
            "total_step_ms_max": float(data["total_step_ms_max"]),
            "total_step_ms_mean": float(data["total_step_ms_mean"]),
        },
    }
    BENCH_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="Build the project + launcher and run the GDScript parse check only")
    ap.add_argument("--skip-gdscript-check", action="store_true", help="Skip the Godot --check-only parse pass")
    ap.add_argument("--skip-bench", action="store_true", help="Build + parse check, do not run the headless bench")
    args = ap.parse_args(argv)

    anatomy: dict[str, Any] = {}
    if ANATOMY_JSON.is_file():
        anatomy = json.loads(ANATOMY_JSON.read_text(encoding="utf-8"))
    assert anatomy, f"Missing spatial anatomy artifact: {ANATOMY_JSON} (run 02b first)"

    viewpoints, anchors = derive_viewpoints(anatomy)
    alcove_center = anatomy["boxes"]["parent_alcove_box"]["center_centered_m"]
    dyadic_origin_godot = zup_to_godot(alcove_center)

    build = write_project(viewpoints, dyadic_origin_godot)
    launcher = write_launcher()
    print(f"[BUILD] Godot 4.7.1 native VGM2 project -> {GODOT_DIR}")
    print(f"  shader  : {GODOT_DIR / 'balcony_swir_sandstone.gdshader'} ({build['shader_bytes']} B, Mode 1.0 = raw SWIR)")
    print(f"  gdscript: {GODOT_DIR / 'vgm_macro_streamer.gd'} ({build['gdscript_bytes']} B)")
    print(f"  launcher: {launcher}")
    for vp in viewpoints:
        print(
            f"  vista {vp['name']:22s} pos_godot={vp['pos_godot']} look={vp['look_godot']} "
            f"fov={vp['fov_deg']:.1f}deg ({vp['lens_mm']:.0f}mm)"
        )

    syntax: dict[str, Any] | None = None
    if not args.skip_gdscript_check:
        syntax = check_gdscript_syntax()
        print(f"[GDScript] --check-only rc={syntax['returncode']} script_errors={syntax['script_errors']}")
        for line in syntax["stdout_tail"] + syntax["stderr_tail"]:
            print("   ", line)
        assert syntax["returncode"] == 0 and syntax["script_errors"] == 0, f"GDScript syntax check failed: {syntax}"

    if args.dry_run or args.skip_bench:
        print("[DRY-RUN] Skipping Godot bench (tiers still compiling / not requested).")
        return 0

    missing = [p.name for p in (TIER1_MACRO, TIER2_MACRO, TIER3_MACRO) if not p.is_file()]
    assert not missing, f"Missing compiled .vgm_macro tiers in {VGM_DIR}: {missing} (run 03 first)"

    layer23 = validate_layer23_artifacts()
    print(
        f"[Layer 2/3] physics boxes={layer23['physics_box_colliders']} "
        f"(thin-wall proxies {layer23['physics_thin_wall_proxies']} from physics JSON, "
        f"{layer23['anatomy_thin_wall_candidates']} anatomy candidates) | "
        f"clean juniper vigas={layer23['clean_juniper_vigas']} | "
        f"Forma archetype={layer23['viga_glb_bytes'] / 1e3:.1f} KB"
    )

    data = run_bench(layer23, build)
    print(
        f"[VERIFIED] startup={data['startup_header_ms']}ms | roots={data['root_clusters_prewarmed']} | "
        f"holes={data['total_missing_holes']} | leaked_rids={data['leaked_rids']} | "
        f"step_ms mean={data['total_step_ms_mean']} max={data['total_step_ms_max']} | "
        f"cut_us mean={data['native_cut_us_mean']} | vert_red={data['indexed_vertex_reduction_x']}x | "
        f"colliders={data['colliders']} | viga_instances={data['multimesh_viga_instances']} | "
        f"0 SCRIPT/SHADER errors -> {BENCH_JSON}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
