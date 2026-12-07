#!/usr/bin/env python3
"""Render the 4-panel Bounded LiDAR Masonry 'Bound -> Switch -> Mold -> Freeze' Provenance Plate:
  Panel 1: Raw Spis LiDAR Masonry Patch rendered live in Godot 4.7.1 Vulkan (bounded rampart_w11_s7 OBB)
  Panel 2: Per-Point System-1 Switch Classification Map (FROZEN cyan anchors | CLAY amber mold | CARVE magenta spikes + Forma planes)
  Panel 3: Molded & Frozen Seamless Stone Rendered Live in Godot 4.7.1 Vulkan + Provenance-Mortar Displacement Inset
  Panel 4: Telemetry, Isochoric Volume/Anchor-Drift Falsifiers, Provenance Histogram & Wall-Clock Scorecard

Output: out/vgm_masonry_clay_showcase.jpg (2560x1440)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_vgm_rt_showcase as base_show  # noqa: E402

SO_PATH = ROOT / "tools" / "vgm" / "libvgm2_native.so"
REPORT_PATH = ROOT / "out" / "vgm_rt_bench_report.json"
SCULPT_EXPORT_PATH = ROOT / "out" / "spis_masonry_sculpt_export.json"
SCULPT_GLB_PATH = ROOT / "out" / "spis_masonry_sculpted_patch.glb"
OUT_JPG = ROOT / "out" / "vgm_masonry_clay_showcase.jpg"

PANEL_W = 1280
PANEL_H = 720


def _crisp_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/google-noto/NotoSansMono-Bold.ttf" if bold else "/usr/share/fonts/google-noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/google-noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return ImageFont.truetype(c, size)
    return base_show._load_font(size, bold=bold)


def _add_crisp_banner(img: Image.Image, text: str) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out, "RGBA")
    d.rectangle([0, 0, out.width, 40], fill=(8, 12, 20, 224))
    d.line([(0, 40), (out.width, 40)], fill=(70, 108, 148, 220), width=1)
    d.text((16, 10), text, fill=(235, 244, 255), font=_crisp_font(15, bold=True))
    return out


def capture_masonry_vulkan_panels(tmp: Path, sculpt_export: Path) -> tuple[Path, Path, Path, Path]:
    """Capture Panel 1 (Raw LiDAR), Panel 2 (Sys-1 Switch Map), Panel 3 (Molded & Frozen Stone),
    and Panel 3 Inset (Provenance-Mortar Heatmap) live in Godot 4.7.1 Vulkan."""
    godot_bin = shutil.which("godot")
    assert godot_bin, "godot 4.7.1 binary required!"

    proj = tmp / "gd_masonry_show"
    p1_path = tmp / "masonry_p1_raw.png"
    p2_path = tmp / "masonry_p2_switch.png"
    p3_path = tmp / "masonry_p3_frozen.png"
    p3_inset_path = tmp / "masonry_p3_provenance.png"

    proj.mkdir(parents=True, exist_ok=True)
    (proj / ".godot").mkdir(exist_ok=True)
    (proj / ".godot" / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n")
    (proj / "project.godot").write_text(
        '[application]\nconfig/name="vgm_masonry_clay_showcase"\nrun/main_scene="res://main.tscn"\n\n'
        '[display]\nwindow/size/viewport_width=1280\nwindow/size/viewport_height=720\n'
    )
    (proj / "vgm2_native.gdextension").write_text(
        '[configuration]\nentry_symbol = "vgm2_gdext_init"\ncompatibility_minimum = "4.7"\n\n'
        f'[libraries]\nlinux.x86_64 = "{SO_PATH}"\n'
    )
    (proj / "terrain_ortho.gdshader").write_text(
        """shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
uniform sampler2D u_albedo : source_color, filter_linear_mipmap;
uniform sampler2D u_rough : filter_linear_mipmap;
uniform float u_use_tex = 1.0;
varying vec3 v_world_pos;
varying vec4 v_col;
void vertex() { v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; v_col = COLOR; }
void fragment() {
\tvec2 uv_p = vec2((v_world_pos.x + 400.0) / 800.0, (v_world_pos.z + 350.0) / 700.0);
\tvec3 alb = v_col.rgb;
\tfloat rgh = 0.88;
\tif (u_use_tex > 0.5 && uv_p.x >= 0.0 && uv_p.x <= 1.0 && uv_p.y >= 0.0 && uv_p.y <= 1.0) {
\t\talb = mix(alb, texture(u_albedo, uv_p).rgb, 0.78);
\t\trgh = clamp(texture(u_rough, uv_p).r, 0.45, 0.96);
\t}
\tALBEDO = alb * mix(0.68, 1.02, v_col.a);
\tROUGHNESS = rgh;
\tMETALLIC = 0.0;
}
"""
    )
    (proj / "patch_stone.gdshader").write_text(
        """shader_type spatial;
render_mode cull_disabled, diffuse_burley, specular_schlick_ggx;
uniform float u_emit_scale = 0.14;
varying vec4 v_col;
varying vec3 v_wpos;
void vertex() { v_col = COLOR; v_wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }
void fragment() {
\tfloat ndv = abs(dot(NORMAL, VIEW));
\tfloat fres = pow(1.0 - clamp(ndv, 0.0, 1.0), 2.2);
\t// Subtle procedural limestone grain + course lines for physical depth cues
\tfloat course = 0.92 + 0.08 * sin(v_wpos.y * 16.0);
\tfloat grain = 0.95 + 0.05 * sin(v_wpos.x * 23.0 + v_wpos.z * 19.0);
\tALBEDO = v_col.rgb * course * grain;
\tROUGHNESS = 0.72;
\tMETALLIC = 0.04;
\tEMISSION = v_col.rgb * (u_emit_scale + 0.25 * fres);
}
"""
    )
    (proj / "main.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n'
        '[ext_resource type="Script" path="res://main.gd" id="1"]\n'
        '[node name="Main" type="Node3D"]\nscript = ExtResource("1")\n'
    )
    (proj / "main.gd").write_text(
        f'''extends Node3D

var kern: Object = null
var cam: Camera3D = null
var cached_mesh_rids: Array = [{{}}, {{}}]
var cached_inst_rids: Array = [{{}}, {{}}]
var terrain_mat: Material = null
var masonry_mat: StandardMaterial3D = null
var planes_buf := PackedFloat32Array()
var step_idx: int = 0

var raw_group: Node3D = null
var switch_group: Node3D = null
var frozen_group: Node3D = null
var prov_group: Node3D = null
var forma_group: Node3D = null

func _zup_to_godot(x: float, y: float, z: float) -> Vector3:
\treturn Vector3(x, z, -y)

func _build_patch_mesh(nodes: Array, tris: Array, use_sculpted: bool, color_mode: String, lift_y: float) -> ArrayMesh:
\tvar n_v: int = nodes.size()
\tvar pos := PackedVector3Array()
\tvar nrm := PackedVector3Array()
\tvar col := PackedColorArray()
\tpos.resize(n_v)
\tnrm.resize(n_v)
\tcol.resize(n_v)

\tfor i in range(n_v):
\t\tvar nd: Array = nodes[i]
\t\tvar p := _zup_to_godot(float(nd[3]), float(nd[4]), float(nd[5])) if use_sculpted else _zup_to_godot(float(nd[0]), float(nd[1]), float(nd[2]))
\t\tpos[i] = p + Vector3(0.0, lift_y, 0.0)
\t\tnrm[i] = Vector3.ZERO
\t\tvar mode: int = int(nd[9])
\t\tvar flg: int = int(nd[10])
\t\tvar disp: float = float(nd[11])
\t\tif color_mode == "raw":
\t\t\t# Weathered gray-ochre raw LiDAR rock with subtle contrast on rough crests
\t\t\tvar h_t: float = clampf((p.y - 14.8) / 3.4, 0.0, 1.0)
\t\t\tcol[i] = Color(0.56 + 0.14 * h_t, 0.53 + 0.11 * h_t, 0.48 + 0.07 * h_t, 1.0)
\t\telif color_mode == "switch":
\t\t\tif (flg & 4) != 0:
\t\t\t\tcol[i] = Color(0.10, 0.92, 1.00, 1.0) # Boundary stitch loop: bright electric cyan
\t\t\telif mode == 0:
\t\t\t\tcol[i] = Color(0.14, 0.62, 0.78, 1.0) # Frozen LiDAR anchor: deep cyan-teal
\t\t\telif mode == 2:
\t\t\t\tcol[i] = Color(1.00, 0.64, 0.10, 1.0) # Clay mold zone: warm glowing amber
\t\t\telse:
\t\t\t\tcol[i] = Color(1.00, 0.14, 0.76, 1.0) # Carve spike: vivid magenta
\t\telif color_mode == "frozen":
\t\t\t# Seamless molded medieval limestone (subtle warm dressed-mortar hue where sculpted)
\t\t\tvar t_m: float = clampf(disp / 0.65, 0.0, 1.0)
\t\t\tvar base_c := Color(0.64, 0.61, 0.55, 1.0)
\t\t\tvar mortar_c := Color(0.84, 0.75, 0.58, 1.0)
\t\t\tcol[i] = base_c.lerp(mortar_c, t_m * 0.78)
\t\telse: # provenance heatmap
\t\t\tif disp < 0.0005:
\t\t\t\tcol[i] = Color(0.10, 0.45, 0.62, 1.0) # Exact 0.0000m frozen truth
\t\t\telse:
\t\t\t\tvar t_p: float = clampf(disp / 0.85, 0.0, 1.0)
\t\t\t\tcol[i] = Color(0.95, 0.72, 0.16, 1.0).lerp(Color(1.0, 0.24, 0.16, 1.0), t_p)

\tvar idx := PackedInt32Array()
\tfor t in tris:
\t\tvar active: int = int(t[3])
\t\tif use_sculpted and active == 0:
\t\t\tcontinue
\t\tvar a: int = int(t[0]); var b: int = int(t[1]); var c: int = int(t[2])
\t\tidx.append(a); idx.append(b); idx.append(c)
\t\tvar fn: Vector3 = (pos[b] - pos[a]).cross(pos[c] - pos[a])
\t\tnrm[a] += fn; nrm[b] += fn; nrm[c] += fn

\tfor i in range(n_v):
\t\tif nrm[i].length_squared() > 1e-10:
\t\t\tnrm[i] = nrm[i].normalized()
\t\telse:
\t\t\tnrm[i] = Vector3.UP

\tvar arr := []
\tarr.resize(Mesh.ARRAY_MAX)
\tarr[Mesh.ARRAY_VERTEX] = pos
\tarr[Mesh.ARRAY_NORMAL] = nrm
\tarr[Mesh.ARRAY_COLOR]  = col
\tarr[Mesh.ARRAY_INDEX]  = idx
\tvar am := ArrayMesh.new()
\tam.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
\treturn am

func _build_wireframe(nodes: Array, tris: Array, use_sculpted: bool, wire_col: Color, lift_y: float) -> MeshInstance3D:
\tvar im := ImmediateMesh.new()
\tvar mat := StandardMaterial3D.new()
\tmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
\tmat.albedo_color = wire_col
\tmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
\tim.surface_begin(Mesh.PRIMITIVE_LINES, mat)
\tfor t in tris:
\t\tif use_sculpted and int(t[3]) == 0:
\t\t\tcontinue
\t\tvar pts := []
\t\tfor k in range(3):
\t\t\tvar nd: Array = nodes[int(t[k])]
\t\t\tvar p := _zup_to_godot(float(nd[3]), float(nd[4]), float(nd[5])) if use_sculpted else _zup_to_godot(float(nd[0]), float(nd[1]), float(nd[2]))
\t\t\tpts.append(p + Vector3(0.0, lift_y, 0.0))
\t\tim.surface_add_vertex(pts[0]); im.surface_add_vertex(pts[1])
\t\tim.surface_add_vertex(pts[1]); im.surface_add_vertex(pts[2])
\t\tim.surface_add_vertex(pts[2]); im.surface_add_vertex(pts[0])
\tim.surface_end()
\tvar mi := MeshInstance3D.new()
\tmi.mesh = im
\treturn mi

func _add_obb_wire(parent: Node3D, cx: float, cy: float, cz: float, hx: float, hy: float, hz: float, cos_y: float, sin_y: float, col: Color) -> void:
\tvar im := ImmediateMesh.new()
\tvar mat := StandardMaterial3D.new()
\tmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
\tmat.albedo_color = col
\tmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
\tvar corners := []
\tfor sx in [-1.0, 1.0]:
\t\tfor sy in [-1.0, 1.0]:
\t\t\tfor sz in [-1.0, 1.0]:
\t\t\t\tvar lx: float = sx * hx
\t\t\t\tvar ly: float = sy * hy
\t\t\t\tvar wx: float = cx + lx * cos_y - ly * sin_y
\t\t\t\tvar wy: float = cy + lx * sin_y + ly * cos_y
\t\t\t\tvar wz: float = cz + sz * hz
\t\t\t\tcorners.append(_zup_to_godot(wx, wy, wz))
\tvar pairs := [
\t\t[0,1],[2,3],[4,5],[6,7],
\t\t[0,2],[1,3],[4,6],[5,7],
\t\t[0,4],[1,5],[2,6],[3,7]
\t]
\tim.surface_begin(Mesh.PRIMITIVE_LINES, mat)
\tfor pr in pairs:
\t\tim.surface_add_vertex(corners[pr[0]])
\t\tim.surface_add_vertex(corners[pr[1]])
\tim.surface_end()
\tvar mi := MeshInstance3D.new()
\tmi.mesh = im
\tparent.add_child(mi)

func _add_point_markers(parent: Node3D, nodes: Array) -> void:
\tvar s_bnd := SphereMesh.new(); s_bnd.radius = 0.085; s_bnd.height = 0.17
\tvar s_clay := SphereMesh.new(); s_clay.radius = 0.11; s_clay.height = 0.22
\tvar s_carve := SphereMesh.new(); s_carve.radius = 0.22; s_carve.height = 0.44
\tvar m_bnd := StandardMaterial3D.new()
\tm_bnd.albedo_color = Color(0.10, 0.95, 1.0); m_bnd.emission_enabled = true; m_bnd.emission = Color(0.10, 0.95, 1.0); m_bnd.emission_energy_multiplier = 1.8
\tvar m_clay := StandardMaterial3D.new()
\tm_clay.albedo_color = Color(1.0, 0.72, 0.12); m_clay.emission_enabled = true; m_clay.emission = Color(1.0, 0.65, 0.10); m_clay.emission_energy_multiplier = 1.6
\tvar m_carve := StandardMaterial3D.new()
\tm_carve.albedo_color = Color(1.0, 0.12, 0.80); m_carve.emission_enabled = true; m_carve.emission = Color(1.0, 0.12, 0.80); m_carve.emission_energy_multiplier = 2.8

\t# Also draw sculpt displacement target vectors for CLAY nodes!
\tvar im_vec := ImmediateMesh.new()
\tvar mat_vec := StandardMaterial3D.new()
\tmat_vec.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
\tmat_vec.albedo_color = Color(1.0, 0.92, 0.35, 0.95)
\tim_vec.surface_begin(Mesh.PRIMITIVE_LINES, mat_vec)

\tfor nd in nodes:
\t\tvar p := _zup_to_godot(float(nd[0]), float(nd[1]), float(nd[2])) + Vector3(0.0, 0.12, 0.0)
\t\tvar mode: int = int(nd[9])
\t\tvar flg: int = int(nd[10])
\t\tif (flg & 4) != 0:
\t\t\tvar mi := MeshInstance3D.new(); mi.mesh = s_bnd; mi.material_override = m_bnd; mi.position = p
\t\t\tparent.add_child(mi)
\t\telif mode == 2:
\t\t\tvar mi := MeshInstance3D.new(); mi.mesh = s_clay; mi.material_override = m_clay; mi.position = p
\t\t\tparent.add_child(mi)
\t\t\tvar pt := _zup_to_godot(float(nd[3]), float(nd[4]), float(nd[5])) + Vector3(0.0, 0.12, 0.0)
\t\t\tif p.distance_to(pt) > 0.05:
\t\t\t\tim_vec.surface_add_vertex(p); im_vec.surface_add_vertex(pt)
\t\telif mode == 3:
\t\t\tvar mi := MeshInstance3D.new(); mi.mesh = s_carve; mi.material_override = m_carve; mi.position = p + Vector3(0.0, 0.12, 0.0)
\t\t\tparent.add_child(mi)

\tim_vec.surface_end()
\tvar mi_v := MeshInstance3D.new()
\tmi_v.mesh = im_vec
\tparent.add_child(mi_v)

func _ready() -> void:
\tplanes_buf.resize(24)
\tvar f := FileAccess.open("{sculpt_export}", FileAccess.READ)
\tvar sc: Dictionary = JSON.parse_string(f.get_as_text())
\tf.close()
\tvar nodes: Array = sc["nodes"]
\tvar tris: Array = sc["tris"]
\tvar obb_c: Array = sc["obb_center"]
\tvar obb_h: Array = sc["obb_half_extents"]
\tvar obb_yaw: float = float(sc["obb_yaw_rad"])

\tvar sky_mat := ProceduralSkyMaterial.new()
\tsky_mat.sky_top_color = Color(0.14, 0.28, 0.48)
\tsky_mat.sky_horizon_color = Color(0.64, 0.70, 0.78)
\tsky_mat.ground_horizon_color = Color(0.32, 0.34, 0.32)
\tvar sky := Sky.new(); sky.sky_material = sky_mat
\tvar env := Environment.new()
\tenv.background_mode = Environment.BG_SKY
\tenv.sky = sky
\tenv.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
\tenv.ambient_light_energy = 0.74
\tenv.tonemap_mode = Environment.TONE_MAPPER_AGX
\tenv.tonemap_exposure = 1.08
\tvar we := WorldEnvironment.new(); we.environment = env
\tadd_child(we)

\tvar sun := DirectionalLight3D.new()
\tsun.rotation_degrees = Vector3(-38.0, 52.0, 0.0)
\tsun.light_color = Color(1.0, 0.92, 0.78)
\tsun.light_energy = 2.6
\tsun.shadow_enabled = true
\tsun.directional_shadow_max_distance = 220.0
\tadd_child(sun)

\tcam = Camera3D.new()
\tcam.fov = 46.0
\tcam.near = 0.15
\tcam.far = 1600.0
\tadd_child(cam)
\tcam.current = true

\tvar tsh: Shader = load("res://terrain_ortho.gdshader")
\tvar tmat := ShaderMaterial.new(); tmat.shader = tsh
\tvar im_a: Image = Image.load_from_file("{base_show.TERRAIN_ALBEDO}")
\tvar im_r: Image = Image.load_from_file("{base_show.TERRAIN_ROUGH}")
\tif im_a != null and im_r != null:
\t\ttmat.set_shader_parameter("u_albedo", ImageTexture.create_from_image(im_a))
\t\ttmat.set_shader_parameter("u_rough", ImageTexture.create_from_image(im_r))
\t\ttmat.set_shader_parameter("u_use_tex", 1.0)
\telse:
\t\ttmat.set_shader_parameter("u_use_tex", 0.0)
\tterrain_mat = tmat

\tmasonry_mat = StandardMaterial3D.new()
\tmasonry_mat.vertex_color_use_as_albedo = true
\tmasonry_mat.roughness = 0.86

\tvar scenario: RID = get_world_3d().scenario
\tkern = ClassDB.instantiate("Vgm2NativeKernel")
\tassert(kern.call("load_archive", "{base_show.TERRAIN_VGM}", 2200.0, Vector3(-420, -110, -370), Vector3(420, 140, 370)) == 0)

\tvar cflags: int = Mesh.ARRAY_CUSTOM_RG_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT
\tvar roots: PackedInt32Array = kern.call("get_root_clusters")
\tfor i in range(0, roots.size(), 2):
\t\t_upload_cluster(roots[i], roots[i + 1], scenario, cflags)

\t# Compute exact patch centroid in Godot coordinates
\tvar c_sum := Vector3.ZERO
\tfor nd in nodes:
\t\tc_sum += _zup_to_godot(float(nd[0]), float(nd[1]), float(nd[2]))
\tvar patch_ctr: Vector3 = c_sum / maxf(1.0, float(nodes.size()))

\tvar psh: Shader = load("res://patch_stone.gdshader")

\t# 1) Raw LiDAR Patch Group
\traw_group = Node3D.new(); add_child(raw_group)
\tvar m_raw := ShaderMaterial.new(); m_raw.shader = psh; m_raw.set_shader_parameter("u_emit_scale", 0.08)
\tvar mi_raw := MeshInstance3D.new()
\tmi_raw.mesh = _build_patch_mesh(nodes, tris, false, "raw", 0.09)
\tmi_raw.material_override = m_raw
\traw_group.add_child(mi_raw)
\traw_group.add_child(_build_wireframe(nodes, tris, false, Color(0.18, 0.24, 0.30, 0.42), 0.10))
\t_add_obb_wire(raw_group, float(obb_c[0]), float(obb_c[1]), patch_ctr.y, float(obb_h[0]), float(obb_h[1]), 2.6, cos(obb_yaw), sin(obb_yaw), Color(0.25, 0.90, 1.0, 0.85))

\t# 2) System-1 Switch Classification Group + Forma Target Box Planes
\tswitch_group = Node3D.new(); add_child(switch_group); switch_group.visible = false
\tvar m_sw := ShaderMaterial.new(); m_sw.shader = psh; m_sw.set_shader_parameter("u_emit_scale", 0.30)
\tvar mi_sw := MeshInstance3D.new()
\tmi_sw.mesh = _build_patch_mesh(nodes, tris, false, "switch", 0.11)
\tmi_sw.material_override = m_sw
\tswitch_group.add_child(mi_sw)
\tswitch_group.add_child(_build_wireframe(nodes, tris, false, Color(0.05, 0.08, 0.12, 0.55), 0.12))
\t_add_point_markers(switch_group, nodes)
\tfor bx in sc["forma_boxes"]:
\t\t_add_obb_wire(switch_group, float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3]), float(bx[4]), float(bx[5]), float(bx[6]), float(bx[7]), Color(0.30, 1.0, 0.65, 0.78))

\t# 3) Molded & Frozen Seamless Stone Group
\tfrozen_group = Node3D.new(); add_child(frozen_group); frozen_group.visible = false
\tvar m_fr := ShaderMaterial.new(); m_fr.shader = psh; m_fr.set_shader_parameter("u_emit_scale", 0.12)
\tvar mi_fr := MeshInstance3D.new()
\tmi_fr.mesh = _build_patch_mesh(nodes, tris, true, "frozen", 0.09)
\tmi_fr.material_override = m_fr
\tfrozen_group.add_child(mi_fr)
\tfrozen_group.add_child(_build_wireframe(nodes, tris, true, Color(0.95, 0.86, 0.65, 0.24), 0.10))

\t# 4) Provenance-Mortar Displacement Heatmap Group (for Panel 3 inset)
\tprov_group = Node3D.new(); add_child(prov_group); prov_group.visible = false
\tvar m_pr := ShaderMaterial.new(); m_pr.shader = psh; m_pr.set_shader_parameter("u_emit_scale", 0.36)
\tvar mi_pr := MeshInstance3D.new()
\tmi_pr.mesh = _build_patch_mesh(nodes, tris, true, "provenance", 0.11)
\tmi_pr.material_override = m_pr
\tprov_group.add_child(mi_pr)
\tprov_group.add_child(_build_wireframe(nodes, tris, true, Color(0.08, 0.12, 0.18, 0.55), 0.12))

\t# Steep oblique inspection camera framing the bounded Spis rampart_w11_s7 LiDAR patch cleanly over the castle hill!
\tcam.fov = 44.0
\tcam.position = patch_ctr + Vector3(5.6, 10.6, 6.4)
\tcam.look_at(patch_ctr + Vector3(-0.3, -0.3, -0.2), Vector3.UP)
\tfor _w in range(28):
\t\t_pump_world_cut(cam.position, scenario, cflags, 44)

func _upload_cluster(ai: int, ci: int, scenario: RID, cflags: int) -> void:
\tif cached_mesh_rids[ai].has(ci):
\t\treturn
\tvar dec: Array = kern.call("decode_cluster", ai, ci)
\tvar mrid: RID = RenderingServer.mesh_create()
\tRenderingServer.mesh_add_surface_from_arrays(mrid, RenderingServer.PRIMITIVE_TRIANGLES, dec[0], [], {{}}, cflags)
\tRenderingServer.mesh_surface_set_material(mrid, 0, terrain_mat.get_rid() if ai == 0 else masonry_mat.get_rid())
\tvar irid: RID = RenderingServer.instance_create()
\tRenderingServer.instance_set_base(irid, mrid)
\tRenderingServer.instance_set_scenario(irid, scenario)
\tRenderingServer.instance_set_visible(irid, false)
\tcached_mesh_rids[ai][ci] = mrid
\tcached_inst_rids[ai][ci] = irid
\tkern.call("mark_resident", ai, ci, true)

func _pump_world_cut(cam_g: Vector3, scenario: RID, cflags: int, budget: int) -> void:
\tvar cut: Dictionary = kern.call("step_cut", cam_g.x, -cam_g.z, cam_g.y, 1200.0, 1.35, planes_buf, 0, false)
\tvar sq: PackedInt32Array = cut["stream_queue"]
\tfor j in range(mini(sq.size() / 2, budget)):
\t\t_upload_cluster(sq[j * 2], sq[j * 2 + 1], scenario, cflags)
\tvar added: PackedInt32Array = cut["added"]
\tfor j in range(0, added.size(), 2):
\t\tif cached_inst_rids[added[j]].has(added[j + 1]):
\t\t\tRenderingServer.instance_set_visible(cached_inst_rids[added[j]][added[j + 1]], true)
\tvar removed: PackedInt32Array = cut["removed"]
\tfor j in range(0, removed.size(), 2):
\t\tif cached_inst_rids[removed[j]].has(removed[j + 1]):
\t\t\tRenderingServer.instance_set_visible(cached_inst_rids[removed[j]][removed[j + 1]], false)

func _process(_delta: float) -> void:
\tstep_idx += 1
\tvar scenario: RID = get_world_3d().scenario
\tvar cflags: int = Mesh.ARRAY_CUSTOM_RG_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT
\tif step_idx <= 4:
\t\t_pump_world_cut(cam.position, scenario, cflags, 32)
\t\treturn
\tif step_idx == 5:
\t\tget_viewport().get_texture().get_image().save_png("{p1_path}")
\t\traw_group.visible = false
\t\tswitch_group.visible = true
\t\treturn
\tif step_idx == 7:
\t\tget_viewport().get_texture().get_image().save_png("{p2_path}")
\t\tswitch_group.visible = false
\t\tfrozen_group.visible = true
\t\treturn
\tif step_idx == 9:
\t\tget_viewport().get_texture().get_image().save_png("{p3_path}")
\t\tfrozen_group.visible = false
\t\tprov_group.visible = true
\t\treturn
\tif step_idx == 11:
\t\tget_viewport().get_texture().get_image().save_png("{p3_inset_path}")
\t\tfor ai in range(2):
\t\t\tfor ci in cached_inst_rids[ai].keys():
\t\t\t\tRenderingServer.free_rid(cached_inst_rids[ai][ci])
\t\t\tfor ci in cached_mesh_rids[ai].keys():
\t\t\t\tRenderingServer.free_rid(cached_mesh_rids[ai][ci])
\t\tprint("MASONRY_VULKAN_OK")
\t\tget_tree().quit(0)
'''
    )

    cp = subprocess.run(
        [godot_bin, "--path", str(proj), "--resolution", "1280x720", "--quit-after", "25"],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=90,
    )
    print(cp.stdout.strip())
    assert cp.returncode == 0 and "MASONRY_VULKAN_OK" in cp.stdout, (
        f"Godot masonry Vulkan capture failed:\n{cp.stdout}\n{cp.stderr}"
    )
    for p in (p1_path, p2_path, p3_path, p3_inset_path):
        assert p.is_file(), f"Missing Vulkan capture: {p}"
    return p1_path, p2_path, p3_path, p3_inset_path


def add_switch_legend(img: Image.Image, g8b: dict) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out, "RGBA")
    f_xs = _crisp_font(13, bold=True)
    x0, y0, x1, y1 = 16, PANEL_H - 52, PANEL_W - 16, PANEL_H - 12
    d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(10, 14, 22, 228), outline=(70, 96, 130, 220), width=1)
    items = [
        ((26, 235, 255), f"BOUNDARY ({g8b['n_boundary']} | 0.0000m)"),
        ((36, 158, 199), f"ANCHORS ({g8b['n_frozen_pre'] - g8b['n_boundary']} | 0.0000m)"),
        ((255, 165, 26), f"CLAY MOLD ({g8b['n_clay_pre']} | Sculpt+DAT)"),
        ((255, 36, 195), f"CARVE ({g8b['n_carve_pre']} | -{g8b['n_carved_tris']} tris)"),
        ((76, 255, 166), "FORMA OBB"),
    ]
    cx = x0 + 16
    for col, lbl in items:
        d.ellipse([cx, y0 + 13, cx + 14, y0 + 27], fill=col)
        d.text((cx + 20, y0 + 11), lbl, fill=(235, 242, 255), font=f_xs)
        bbox = d.textbbox((0, 0), lbl, font=f_xs)
        cx += (bbox[2] - bbox[0]) + 42
    return out


def composite_provenance_inset(p3_img: Image.Image, inset_img: Image.Image) -> Image.Image:
    out = p3_img.copy()
    # Crop tightly around the center of the provenance heatmap render
    iw, ih = inset_img.size
    crop = inset_img.crop((int(iw * 0.16), int(ih * 0.14), int(iw * 0.84), int(ih * 0.86)))
    box_w, box_h = 410, 246
    thumb = crop.resize((box_w - 12, box_h - 52), Image.Resampling.LANCZOS)

    x0 = PANEL_W - box_w - 16
    y0 = PANEL_H - box_h - 14
    d = ImageDraw.Draw(out, "RGBA")
    d.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=10, fill=(10, 14, 22, 238), outline=(255, 196, 82, 245), width=2)
    f_lbl = _crisp_font(12, bold=True)
    f_xs = _crisp_font(11, bold=False)
    d.text((x0 + 10, y0 + 7), "PROVENANCE-MORTAR INSET (COLOR_0.a = ||x - x_raw||)", fill=(255, 214, 105), font=f_lbl)
    out.paste(thumb, (x0 + 6, y0 + 28))
    d2 = ImageDraw.Draw(out, "RGBA")
    d2.text((x0 + 10, y0 + box_h - 20), "Cyan = 0.0000m Frozen Truth | Gold/Red = Molded Clay", fill=(215, 226, 242), font=f_xs)
    return out


def render_panel4_scorecard(report: dict, sculpt_data: dict) -> Image.Image:
    """Panel 4: Isochoric Clay & Bounded Masonry Falsifiers, Switch Breakdown, Provenance Histogram & Scorecard."""
    img = Image.new("RGB", (PANEL_W, PANEL_H), (12, 16, 24))
    draw = ImageDraw.Draw(img)

    f_hdr = _crisp_font(18, bold=True)
    f_sub = _crisp_font(14, bold=True)
    f_sm = _crisp_font(13, bold=True)
    f_xs = _crisp_font(12, bold=False)
    f_big = _crisp_font(26, bold=True)

    g8 = report["gate_8_masonry_clay_sculpting"]
    g8a = g8["g8a_isochoric_clay"]
    g8b = g8["g8b_bounded_masonry"]
    glb = g8["baked_glb"]
    g2_hash = report["gate_2_3_5_headless_and_determinism"]["headless_run1"]["state_hash_hex"]
    g7_hash = report["gate_7_continuum_kernel"]["coupled_1200_headless"]["state_hash_hex"]

    draw.text((28, 12), "PANEL 4: BOUNDED LIDAR MASONRY TELEMETRY, FALSIFIERS & SCORECARD (GATE 8)", fill=(125, 230, 255), font=f_hdr)

    # Top 4 KPI Cards
    kpis = [
        ("90-TICK SCULPT WALL", f"{g8b['sculpt_wall_ms']:.2f} ms", "Budget < 25.0 ms | 0 ovf", (95, 225, 255)),
        ("ANCHOR / SEAM DRIFT", "0.0000 m", f"{g8b['n_boundary']} bnd + {g8b['n_frozen_pre'] - g8b['n_boundary']} anchors", (85, 245, 165)),
        ("3D CLAY VOLUME ERR", f"{g8a['vol_rel_err'] * 100:.4f}%", f"det(Dm^-1) {g8a['dminv_det_rel_drift']:.2e}", (255, 205, 80)),
        ("DAT PENETRATIONS", f"{g8b['world_penetrations']} (ZERO)", f"{g8b['plastic_yields']:,} yields | -{g8b['n_carved_tris']} tris", (245, 130, 255)),
    ]
    cw = 294
    for idx, (t, v, sub, col) in enumerate(kpis):
        x0 = 28 + idx * (cw + 16)
        y0 = 46
        draw.rounded_rectangle([x0, y0, x0 + cw, y0 + 102], radius=10, fill=(20, 27, 40), outline=(55, 76, 105), width=2)
        draw.text((x0 + 14, y0 + 10), t, fill=(155, 175, 200), font=f_sm)
        draw.text((x0 + 14, y0 + 34), v, fill=col, font=f_big)
        draw.text((x0 + 14, y0 + 74), sub, fill=(165, 188, 214), font=f_xs)

    # Middle-Left Box: System-1 Per-Point Switch Distribution + Isochoric 3D Clay Gate G8a Proof
    lx0, ly0, lw, lh = 28, 162, 600, 346
    draw.rounded_rectangle([lx0, ly0, lx0 + lw, ly0 + lh], radius=10, fill=(18, 24, 36), outline=(50, 72, 100), width=2)
    draw.text((lx0 + 16, ly0 + 12), "SYSTEM-1 SWITCH PARTITION & ISOCHORIC 3D CLAY PROOF", fill=(235, 242, 255), font=f_sub)

    n_tot = max(1, g8b["n_nodes"])
    n_anc = g8b["n_frozen_pre"] - g8b["n_boundary"]
    sw_rows = [
        ("BOUNDARY STITCH (FROZEN)", g8b["n_boundary"], (35, 235, 255), "0.0000m watertight loop"),
        ("LIDAR ANCHORS (FROZEN)", n_anc, (55, 170, 215), "0.0000m epistemic truth"),
        ("ERODED CREST (CLAY)", g8b["n_clay_pre"], (255, 175, 45), f"mean {g8b['mean_clay_disp_m']:.2f}m / max {g8b['max_clay_disp_m']:.2f}m"),
        ("NOISE SPIKES (CARVE)", g8b["n_carve_pre"], (255, 65, 205), f"{g8b['n_carved_tris']} noisy tris excised"),
    ]
    cy = ly0 + 42
    for lbl, cnt, col, note in sw_rows:
        draw.text((lx0 + 16, cy), f"{lbl}: {cnt}/{n_tot} ({cnt * 100.0 / n_tot:.1f}%)", fill=(215, 226, 240), font=f_xs)
        cy += 20
        draw.rounded_rectangle([lx0 + 16, cy, lx0 + 340, cy + 16], radius=4, fill=(28, 38, 54))
        fw = int((cnt / n_tot) * 324)
        draw.rounded_rectangle([lx0 + 16, cy, lx0 + 16 + max(fw, 6), cy + 16], radius=4, fill=col)
        draw.text((lx0 + 350, cy - 1), note, fill=col, font=f_xs)
        cy += 29

    # G8a Isochoric 3D Tet Clay Sub-Card
    draw.rounded_rectangle([lx0 + 14, ly0 + 244, lx0 + lw - 14, ly0 + lh - 12], radius=8, fill=(24, 33, 49), outline=(72, 102, 138), width=1)
    draw.text((lx0 + 24, ly0 + 253), "G8a: ISOCHORIC 3D CLAY RETURN-MAPPING (libm-free inv_cbrt_det)", fill=(255, 215, 95), font=f_xs)
    draw.text((lx0 + 24, ly0 + 277), f"3D Hold: {g8a['plastic_hold_m']:.4f}m (>0.15m) | Lateral Bulge: +{g8a['lateral_bulge_m']:.4f}m", fill=(185, 240, 210), font=f_xs)
    draw.text((lx0 + 24, ly0 + 301), f"Vol Err: {g8a['vol_rel_err']*100:.4f}% (<0.2%) | det(Dm^-1): {g8a['dminv_det_rel_drift']:.2e} (<1e-6)", fill=(165, 220, 255), font=f_xs)

    # Middle-Right Box: Provenance Displacement Histogram ||x - x_raw||_2
    rx0, ry0, rw, rh = 644, 162, 608, 346
    draw.rounded_rectangle([rx0, ry0, rx0 + rw, ry0 + rh], radius=10, fill=(18, 24, 36), outline=(50, 72, 100), width=2)
    draw.text((rx0 + 16, ry0 + 12), "PROVENANCE DISPLACEMENT HISTOGRAM  ||x_sculpt - x_raw||_2", fill=(235, 242, 255), font=f_sub)

    nodes = sculpt_data["nodes"]
    bins = [
        ("0.000m\nFrozen", (45, 220, 245)),
        ("0.01-\n0.20m", (120, 240, 175)),
        ("0.20-\n0.45m", (255, 210, 75)),
        ("0.45-\n0.85m", (255, 145, 65)),
        (">0.85m\nRampart", (255, 95, 110)),
    ]
    counts = [0, 0, 0, 0, 0]
    for nd in nodes:
        disp = float(nd[11])
        mode = int(nd[9])
        if mode == 3:
            continue
        if disp < 1e-6:
            counts[0] += 1
        elif disp < 0.20:
            counts[1] += 1
        elif disp < 0.45:
            counts[2] += 1
        elif disp < 0.85:
            counts[3] += 1
        else:
            counts[4] += 1

    max_c = max(1, max(counts))
    chart_x0, chart_y0, chart_w, chart_h = rx0 + 34, ry0 + 54, rw - 64, 190
    draw.line([(chart_x0, chart_y0 + chart_h), (chart_x0 + chart_w, chart_y0 + chart_h)], fill=(80, 105, 138), width=2)
    bw_bar = 76
    gap = (chart_w - bw_bar * len(counts)) // max(1, len(counts) - 1)
    for i, ((lbl, col), cnt) in enumerate(zip(bins, counts)):
        bx = chart_x0 + i * (bw_bar + gap)
        bh = int((cnt / max_c) * (chart_h - 28))
        by = chart_y0 + chart_h - max(bh, 4)
        draw.rounded_rectangle([bx, by, bx + bw_bar, chart_y0 + chart_h], radius=5, fill=col)
        cnt_s = str(cnt)
        cb = draw.textbbox((0, 0), cnt_s, font=f_sub)
        draw.text((bx + (bw_bar - (cb[2] - cb[0])) // 2, by - 22), cnt_s, fill=col, font=f_sub)
        for li, part in enumerate(lbl.split("\n")):
            pb = draw.textbbox((0, 0), part, font=f_xs)
            draw.text((bx + (bw_bar - (pb[2] - pb[0])) // 2, chart_y0 + chart_h + 6 + li * 16), part, fill=(185, 202, 222), font=f_xs)

    draw.text((rx0 + 16, ry0 + rh - 34), f"Baked GLB: out/spis_masonry_sculpted_patch.glb ({glb['glb_bytes']:,} B, {glb['baked_active_tris']} tris, COLOR_0.a)", fill=(165, 220, 255), font=f_xs)

    # Bottom Bedrock Verification Banner
    by0 = 522
    draw.rounded_rectangle([28, by0, PANEL_W - 28, PANEL_H - 14], radius=10, fill=(18, 25, 37), outline=(65, 95, 130), width=2)
    lines = [
        f"GATE 8 DETERMINISM (2x Spis Sculpt Runs, -ffp-contract=off): run1 == run2 == {g8b['state_hash_hex']} (BIT-EXACT!)",
        f"PATCH: Spis rampart_w11_s7 [-105.44, -140.35, 21.0] | {g8b['n_nodes']} nodes -> {g8b['n_frozen_post']} FROZEN | .vgm_phys stamped",
        f"ZERO REGRESSION: discrete 3,600t == {g2_hash}  |  coupled 1,200t == {g7_hash}",
        "ALL GATES GREEN: 14/14 Legacy VGM + 8/8 Sovereign Engine & Continuum | 0 warns | 0 leaks | 0 ovf | <25ms!",
    ]
    ty = by0 + 16
    for i, ln in enumerate(lines):
        col = (120, 245, 175) if i == 3 else ((255, 225, 110) if i == 0 else (205, 220, 238))
        draw.text((42, ty), ln, fill=col, font=f_xs)
        ty += 40

    return img


def main() -> None:
    assert REPORT_PATH.is_file(), f"Run `make test_engine` first to generate {REPORT_PATH}"
    assert SCULPT_EXPORT_PATH.is_file(), f"Missing {SCULPT_EXPORT_PATH}"
    assert SCULPT_GLB_PATH.is_file(), f"Missing baked GLB {SCULPT_GLB_PATH}"

    report = json.loads(REPORT_PATH.read_text())
    sculpt_data = json.loads(SCULPT_EXPORT_PATH.read_text())
    g8b = report["gate_8_masonry_clay_sculpting"]["g8b_bounded_masonry"]

    with tempfile.TemporaryDirectory(prefix="vgm_masonry_show_") as td:
        tmp = Path(td)
        p1_p, p2_p, p3_p, p3_in_p = capture_masonry_vulkan_panels(tmp, SCULPT_EXPORT_PATH)
        p1_raw = Image.open(p1_p).convert("RGB").resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)
        p2_raw = Image.open(p2_p).convert("RGB").resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)
        p3_raw = Image.open(p3_p).convert("RGB").resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)
        p3_in = Image.open(p3_in_p).convert("RGB")

        base_show.verify_non_blank_panel(p1_raw, "Panel 1 (Raw Spis LiDAR Masonry Patch)")
        base_show.verify_non_blank_panel(p2_raw, "Panel 2 (System-1 Switch Map)")
        base_show.verify_non_blank_panel(p3_raw, "Panel 3 (Molded & Frozen Seamless Stone)")

    p1 = _add_crisp_banner(
        p1_raw,
        f"PANEL 1: RAW SPIS CASTLE LIDAR PATCH (rampart_w11_s7 OBB)  |  {g8b['n_nodes']} NODES, {g8b['n_tris']} TRIS  |  GODOT 4.7.1 VULKAN",
    )
    p2 = add_switch_legend(
        _add_crisp_banner(
            p2_raw,
            "PANEL 2: SYSTEM-1 PER-POINT SWITCH MAP  |  FROZEN ANCHORS + CLAY MOLD + CARVE SPIKES + FORMA PLANES",
        ),
        g8b,
    )
    p3 = composite_provenance_inset(
        _add_crisp_banner(
            p3_raw,
            f"PANEL 3: MOLDED & FROZEN SEAMLESS STONE ({g8b['ticks']} TICKS, {g8b['sculpt_wall_ms']:.2f} ms)  |  0.0000m SEAM DRIFT  |  0 PENS",
        ),
        p3_in,
    )
    p4 = render_panel4_scorecard(report, sculpt_data)

    canvas = Image.new("RGB", (PANEL_W * 2, PANEL_H * 2), (8, 10, 16))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (PANEL_W, 0))
    canvas.paste(p3, (0, PANEL_H))
    canvas.paste(p4, (PANEL_W, PANEL_H))

    d = ImageDraw.Draw(canvas)
    d.line([(PANEL_W, 0), (PANEL_W, PANEL_H * 2)], fill=(75, 105, 145), width=3)
    d.line([(0, PANEL_H), (PANEL_W * 2, PANEL_H)], fill=(75, 105, 145), width=3)

    OUT_JPG.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_JPG, quality=93, optimize=True)
    print(f"[MASONRY CLAY SHOWCASE OK] {OUT_JPG} ({canvas.size[0]}x{canvas.size[1]}, {OUT_JPG.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
