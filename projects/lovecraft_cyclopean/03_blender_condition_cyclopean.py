"""Stage 3 — Headless Blender 5.3 Cyclopean Masonry Conditioning, Vertex Welding,
BVHTree Hemisphere Cavity-AO Bake & Export -> Godot 4.7.1 First-Person Walking Sim.

Generates a tileable 512x512 cyclopean irregular Jurassic sandstone / wet R'lyeh basalt
masonry texture (`6x8 foot` = `1.8m x 2.4m` block scale per `At the Mountains of Madness`),
welds split Forma vertices (`remove_doubles`), projects true world-scale cyclopean UVs,
bakes real BVHTree hemisphere Cavity-AO + convex bevel edge highlights into `COLOR_0`,
caps OpenGL 3 `metallic <= 0.60`, and exports 6 single-mesh `.glb` modules directly into
`projects/lovecraft_cyclopean/godot_walker/assets/models/`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from PIL import Image

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vgm_core import forma_engine as F  # noqa: E402
from tools.forma_to_game import finalize_active_color_attribute  # noqa: E402
WORK_DIR = ROOT / "projects" / "lovecraft_cyclopean"
STAGE1_DIR = WORK_DIR / "stage1_forma"
GODOT_MODELS = WORK_DIR / "godot_walker" / "assets" / "models"
GODOT_TEX = WORK_DIR / "godot_walker" / "assets" / "textures"

MODULES = [
    "cyclopean_causeway",
    "star_rampart_citadel",
    "elder_conical_spires",
    "escher_godel_bridges",
    "rlyeh_cylinder_sanctum",
    "godelian_strange_loop_core",
]

# Slot -> (tint_rgb, metallic, roughness, emission_rgb | None, emission_strength, use_masonry_tex)
SLOT_SPECS: dict[str, tuple[tuple[float, float, float], float, float, tuple[float, float, float] | None, float, bool]] = {
    "lc_basalt_night":    ((0.26, 0.30, 0.34), 0.08, 0.84, None, 0.0, True),
    "lc_schist_slate":    ((0.40, 0.46, 0.50), 0.05, 0.78, None, 0.0, True),
    "lc_rlyeh_green":     ((0.28, 0.48, 0.42), 0.14, 0.68, (0.04, 0.14, 0.11), 0.12, True),
    "lc_sandstone_old":   ((0.62, 0.60, 0.54), 0.00, 0.84, None, 0.0, True),
    "lc_bronze_eldritch": ((0.52, 0.64, 0.46), 0.54, 0.38, (0.08, 0.16, 0.10), 0.15, True),
    "lc_gold_cartouche":  ((0.86, 0.70, 0.32), 0.58, 0.30, (0.48, 0.36, 0.10), 0.32, True),
    "lc_abyss_phosphor":  ((0.32, 0.96, 0.78), 0.00, 0.18, (0.20, 0.94, 0.74), 2.80, False),
    "lc_void_dark":       ((0.10, 0.14, 0.16), 0.00, 0.94, None, 0.0, True),
}


def generate_cyclopean_textures() -> Path:
    """Create crisp tileable 512x512 cyclopean ashlar masonry (6x8 ft block proportions) + ground expanse texture."""
    GODOT_TEX.mkdir(parents=True, exist_ok=True)
    res = 512
    rng = np.random.default_rng(1931)  # Year At the Mountains of Madness was written!

    # 1. Cyclopean irregular ashlar stone courses + weathered glacial pits + carved horizontal strata
    img = np.full((res, res), 0.76, dtype=np.float32)
    # Periodic multi-octave rock grain
    for freq, amp in ((8, 0.10), (16, 0.07), (32, 0.05), (64, 0.04)):
        g = rng.normal(0.0, 1.0, (freq, freq)).astype(np.float32)
        pil_g = Image.fromarray(np.clip((g * 0.25 + 0.5) * 255, 0, 255).astype(np.uint8)).resize((res, res), Image.Resampling.BILINEAR)
        img += ((np.asarray(pil_g, dtype=np.float32) / 255.0) - 0.5) * amp * 2.0

    # Irregular cyclopean stone courses (6 courses vertically, staggered massive blocks!)
    courses = [0, 84, 174, 258, 348, 430, 512]
    for ci in range(len(courses) - 1):
        y0, y1 = courses[ci], courses[ci + 1]
        n_blocks = 3 if ci % 2 == 0 else 4
        off = (ci * 67) % res
        bw = res // n_blocks
        # Per-block value variation
        for bi in range(n_blocks):
            x0 = (off + bi * bw) % res
            x1 = x0 + bw
            tone = float(rng.uniform(-0.10, 0.10))
            if x1 <= res:
                img[y0:y1, x0:x1] += tone
            else:
                img[y0:y1, x0:res] += tone
                img[y0:y1, 0:x1 - res] += tone
            # Deep vertical mortar seam
            for dx in range(-2, 3):
                img[y0:y1, (x0 + dx) % res] *= (0.48 if abs(dx) <= 1 else 0.74)
        # Deep horizontal cyclopean bedding seam
        for dy in range(-2, 3):
            img[(y0 + dy) % res, :] *= (0.44 if abs(dy) <= 1 else 0.72)

    img = np.clip(img, 0.14, 1.0)
    rgb = np.stack([img * 0.94, img * 0.99, img * 1.02], axis=-1)
    masonry_p = GODOT_TEX / "cyclopean_masonry.png"
    Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8)).save(masonry_p)

    # 2. Vast Desolate Antarctic / Basalt Plain Ground Texture (subtle dark slate frost drifts)
    grd = np.full((res, res), 0.22, dtype=np.float32)
    for freq, amp in ((6, 0.08), (18, 0.05), (48, 0.03)):
        g = rng.normal(0.0, 1.0, (freq, freq)).astype(np.float32)
        pil_g = Image.fromarray(np.clip((g * 0.25 + 0.5) * 255, 0, 255).astype(np.uint8)).resize((res, res), Image.Resampling.BICUBIC)
        grd += ((np.asarray(pil_g, dtype=np.float32) / 255.0) - 0.5) * amp * 2.0
    grd = np.clip(grd, 0.08, 0.45)
    g_rgb = np.stack([grd * 0.82, grd * 0.96, grd * 1.05], axis=-1)
    Image.fromarray(np.clip(g_rgb * 255, 0, 255).astype(np.uint8)).save(GODOT_TEX / "desolate_plain.png")
    return masonry_p


def _fibonacci_hemisphere(n: int = 16) -> list[Vector]:
    dirs: list[Vector] = []
    golden = 2.399963229728653
    for i in range(n):
        u = (i + 0.5) / n
        z = math.sqrt(0.14 + 0.86 * u)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = i * golden
        dirs.append(Vector((r * math.cos(th), r * math.sin(th), z)).normalized())
    return dirs


_HEMI = _fibonacci_hemisphere(16)


def _apply_world_box_uvs(bm: bmesh.types.BMesh, tiles_per_m: float = 0.085) -> None:
    """0.085 tiles/m => each 512px tile spans ~11.8m => ~2.0m x 2.8m cyclopean blocks (~6x8 feet!)."""
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * tiles_per_m, co.y * tiles_per_m
            elif ax >= ay:
                u, v = co.y * tiles_per_m, co.z * tiles_per_m
            else:
                u, v = co.x * tiles_per_m, co.z * tiles_per_m
            loop[uv_layer].uv = (u, v)


def _bake_bvh_cavity_ao(bm: bmesh.types.BMesh, ray_dist: float = 12.0) -> tuple[float, float]:
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)

    zs = [v.co.z for v in bm.verts]
    z_min = min(zs) if zs else 0.0
    z_span = max(4.0, (max(zs) - z_min) if zs else 10.0)

    edge_hi: list[float] = []
    for v in bm.verts:
        hi = 0.0
        for e in v.link_edges:
            if len(e.link_faces) == 2:
                ang = e.calc_face_angle(0.0)
                if ang > 0.38:
                    f0, f1 = e.link_faces[0], e.link_faces[1]
                    if f0.normal.dot(f1.calc_center_median() - f0.calc_center_median()) < 0.0:
                        hi = max(hi, min(1.0, (ang - 0.38) / 1.1))
        edge_hi.append(hi)

    vert_ao: list[float] = []
    for v in bm.verts:
        n = v.normal
        if n.length_squared < 1e-10:
            vert_ao.append(1.0)
            continue
        n = n.normalized()
        up = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.92 else Vector((1.0, 0.0, 0.0))
        t1 = n.cross(up).normalized()
        t2 = n.cross(t1).normalized()
        orig = v.co + n * 0.06
        occ = 0.0
        for dl in _HEMI:
            dw = t1 * dl.x + t2 * dl.y + n * dl.z
            hit, _hn, _idx, dist = bvh.ray_cast(orig, dw, ray_dist)
            if hit is not None and dist > 0.04:
                occ += 1.0 - (dist / ray_dist) * 0.65
        ao = max(0.24, 1.0 - (occ / len(_HEMI)) * 0.62)
        vert_ao.append(ao)

    for layer in list(bm.loops.layers.color):
        bm.loops.layers.color.remove(layer)
    for layer in list(bm.loops.layers.float_color):
        bm.loops.layers.float_color.remove(layer)
    col_layer = bm.loops.layers.float_color.new("COLOR_0")
    min_v, max_v = 1.0, 0.0
    for f in bm.faces:
        for loop in f.loops:
            vi = loop.vert.index
            uz = max(0.0, min(1.0, (loop.vert.co.z - z_min) / z_span))
            # Monumental vertical grounding gradient (darker damp sea-moss base -> paler polar-lit summits!)
            grad = 0.72 + 0.32 * (uz ** 0.75)
            val = max(0.22, min(1.16, vert_ao[vi] * grad + edge_hi[vi] * 0.16))
            min_v = min(min_v, val)
            max_v = max(max_v, val)
            c = min(1.0, val)
            loop[col_layer] = (c, c, c, 1.0)
    return min_v, max_v


def _replace_materials_in_place(obj: bpy.types.Object, masonry_img: bpy.types.Image) -> None:
    for i, old_m in enumerate(obj.data.materials):
        if old_m is None:
            continue
        slot = old_m.name
        spec = SLOT_SPECS.get(slot)
        if spec is None:
            continue
        tint, metal, rough, emit_rgb, emit_e, use_tex = spec
        mat = bpy.data.materials.new(name=slot)
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Metallic"].default_value = metal
        bsdf.inputs["Roughness"].default_value = rough
        if emit_rgb is not None and emit_e > 0.0:
            bsdf.inputs["Emission Color"].default_value = (emit_rgb[0], emit_rgb[1], emit_rgb[2], 1.0)
            bsdf.inputs["Emission Strength"].default_value = emit_e
        if use_tex:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = masonry_img
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["B"].default_value = (tint[0], tint[1], tint[2], 1.0)
            nt.links.new(tex.outputs["Color"], mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = (tint[0], tint[1], tint[2], 1.0)
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        obj.data.materials[i] = mat


def main() -> None:
    GODOT_MODELS.mkdir(parents=True, exist_ok=True)
    masonry_p = generate_cyclopean_textures()
    t_all = time.perf_counter()

    print("=== STAGE 3: Blender 5.3 Conditioning + Welding + BVH Cavity-AO Bake (6 Ultra-Cyclopean Modules) ===")
    report: dict[str, dict] = {}
    tot_tris = 0
    for name in MODULES:
        t0 = time.perf_counter()
        in_glb = STAGE1_DIR / f"{name}.glb"
        out_glb = GODOT_MODELS / f"{name}.glb"

        bpy.ops.wm.read_factory_settings(use_empty=True)
        masonry_img = bpy.data.images.load(str(masonry_p), check_existing=True)
        masonry_img.pack()
        bpy.ops.import_scene.gltf(filepath=str(in_glb))

        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        in_nodes = len(meshes)
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        if len(meshes) > 1:
            bpy.ops.object.join()
        obj = bpy.context.view_layer.objects.active
        obj.name = name

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        vb = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-3)
        va = len(bm.verts)
        sharp_rad = math.radians(34.0)
        for e in bm.edges:
            e.smooth = not (len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= sharp_rad)
        _apply_world_box_uvs(bm, tiles_per_m=0.085)
        ao_min, ao_max = _bake_bvh_cavity_ao(bm, ray_dist=14.0)
        bm.to_mesh(obj.data)
        bm.free()
        finalize_active_color_attribute(obj.data, "COLOR_0")

        _replace_materials_in_place(obj, masonry_img)

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_normals=True,
            export_texcoords=True,
            export_vertex_color="ACTIVE",
            export_all_vertex_colors=False,
            export_materials="EXPORT",
        )
        vcols = F.inspect_glb_vertex_colors(out_glb)
        if "COLOR_0" not in vcols or "COLOR_1" in vcols or vcols["COLOR_0"]["std"] < 1e-3:
            raise RuntimeError(f"Post-export COLOR_0 QA failed on {out_glb.name}: {vcols}")
        tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
        tot_tris += tris
        dt_ms = (time.perf_counter() - t0) * 1000.0
        kb = out_glb.stat().st_size / 1024.0
        print(f"  [{name:27s}] nodes {in_nodes:2d}->1 | verts {vb:5d}->{va:5d} | tris {tris:5d} | AO [{ao_min:.2f}..{ao_max:.2f}] | COLOR_0 std={vcols['COLOR_0']['std']:.3f} | {kb:6.1f} KB | {dt_ms:5.1f} ms")
        report[name] = {
            "in_nodes": in_nodes,
            "tris": tris,
            "ao": [round(ao_min, 3), round(ao_max, 3)],
            "exported_color_0": vcols["COLOR_0"],
            "kb": round(kb, 1),
            "ms": round(dt_ms, 1),
        }

    (WORK_DIR / "stage2_blender_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nStage 3 complete: 6 single-mesh cyclopean GLBs, {tot_tris:,} total tris in {time.perf_counter() - t_all:.2f}s -> {GODOT_MODELS}")


if __name__ == "__main__":
    main()
