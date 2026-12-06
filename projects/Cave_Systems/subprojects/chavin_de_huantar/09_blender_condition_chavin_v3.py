"""Step 3c (Chavín de Huántar V3) — Headless Blender 5.3 Material, UV, BVH Cavity-AO & Texture Conditioner.

Conditions all 3 forensic-patched V2.1 Forma GLBs into game- & VORK-ready textured assets:
  - `forma_src/chavin_v2_above_ground.glb`          -> `conditioned_glb/chavin_v3_above_ground_textured.glb` (+ `_col.json`)
  - `forma_src/chavin_v2_subterranean_galleries.glb` -> `conditioned_glb/chavin_v3_subterranean_textured.glb` (+ `_col.json`)
  - `forma_src/chavin_v2_master_cutaway.glb`         -> `conditioned_glb/chavin_v3_cutaway_textured.glb`

Follows StopMo Studio `tools/forma_to_game.py` invariants:
  1. Consolidates multi-part Forma GLB into 1 multi-material mesh (preserving exact material slots)
  2. Welds split Forma vertices (`remove_doubles`, `dist=1e-4`) + marks crisp sharp dihedral edges (`34 deg`)
  3. Projects cardinality-calibrated isotropic world-scale UVs (`periodic_module` coursed ashlar/flagstones,
     cylindrical `scroll_slice` Circular Plaza carved orthostats, and `singleton_axial` east-facing Lanzón relief!)
  4. Bakes real `BVHTree` hemisphere Cavity-AO + convex bevel edge highlights into sole active linear `FLOAT_COLOR` `COLOR_0`
  5. Replaces materials in-place (zero `.001` collisions, OpenGL3 `metallic <= 0.62`, grazing specular damped on dry masonry)
  6. Emits simplified AABB collision boxes (`<stem>_col.json`) for Godot 4 Stage 4 walksim.

Usage:
    /home/bill/.local/bin/blender -b --factory-startup --gpu-backend opengl -noaudio \
        --python projects/Cave_Systems/subprojects/chavin_de_huantar/09_blender_condition_chavin_v3.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.forma_to_game import finalize_active_color_attribute, replace_material_slot_inplace

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "chavin_de_huantar"
FORMA_DIR = SUB_ROOT / "forma_src"
TEX_MANIFEST = SUB_ROOT / "textures" / "texture_manifest.json"
OUT_DIR = SUB_ROOT / "conditioned_glb"


def _hemi(n: int = 18) -> list[Vector]:
    golden = 2.399963229728653
    out: list[Vector] = []
    for i in range(n):
        u = (i + 0.5) / n
        z = math.sqrt(0.12 + 0.88 * u)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = i * golden
        out.append(Vector((r * math.cos(th), r * math.sin(th), z)).normalized())
    return out


def _load_image(path: str, *, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def _configure_material_inplace(
    obj: bpy.types.Object,
    slot_idx: int,
    slot_name: str,
    tex_entry: dict | None,
) -> None:
    mat = replace_material_slot_inplace(obj, slot_idx, slot_name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Defaults per slot
    if slot_name == "chavin_torch_flame":
        bsdf.inputs["Base Color"].default_value = (1.0, 0.68, 0.25, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.20
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Emission Color"].default_value = (1.0, 0.58, 0.16, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 2.4
        return

    is_water = slot_name == "chavin_canal_water"
    is_black = slot_name == "chavin_black_limestone"
    is_lanzon = slot_name == "chavin_lanzon_granite"

    metallic = 0.10 if is_water else (0.04 if is_black else 0.0)
    rough_def = 0.05 if is_water else (0.42 if is_black else (0.66 if is_lanzon else 0.84))
    norm_strength = 1.45 if is_lanzon else (1.25 if slot_name == "chavin_circular_orthostat" else (0.65 if is_water else 1.05))

    bsdf.inputs["Metallic"].default_value = min(0.62, max(0.0, metallic))
    bsdf.inputs["Roughness"].default_value = rough_def
    if "Specular IOR Level" in bsdf.inputs and not is_water and not is_black and rough_def >= 0.72:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22

    if tex_entry:
        if "albedo" in tex_entry:
            t_alb = nt.nodes.new("ShaderNodeTexImage")
            t_alb.image = _load_image(tex_entry["albedo"], colorspace="sRGB")
            nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
        if "rough" in tex_entry:
            t_rgh = nt.nodes.new("ShaderNodeTexImage")
            t_rgh.image = _load_image(tex_entry["rough"], colorspace="Non-Color")
            nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
        if "normal" in tex_entry:
            t_nrm = nt.nodes.new("ShaderNodeTexImage")
            t_nrm.image = _load_image(tex_entry["normal"], colorspace="Non-Color")
            nrm = nt.nodes.new("ShaderNodeNormalMap")
            nrm.inputs["Strength"].default_value = norm_strength
            nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
            nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])


def _apply_chavin_zone_uvs(bm: bmesh.types.BMesh, slot_names: list[str], manifest: dict) -> None:
    """Cardinality-aware isotropic world-scale UVs (periodic masonry, cylindrical scroll orthostats, singleton Lanzón)."""
    uv_layer = bm.loops.layers.uv.verify()
    cp_cx, cp_cy = 44.12, 0.0
    cp_z0, cp_h = 7.95, 3.20
    lz_cx, lz_cy = 0.32, 0.0
    lz_z0, lz_z1 = 12.75, 17.28

    for f in bm.faces:
        sname = slot_names[f.material_index] if f.material_index < len(slot_names) else ""
        sc = float(manifest.get(sname, {}).get("uv_scale_tiles_per_m", 0.32))
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        fc = f.calc_center_median()

        # 1. Singleton-axial Lanzón Great Image (4.53 m knife-blade stela at (0.32, 0.0, Z in [12.54..17.07]))
        # Isotropic arc-unwrapped projection across both angled East cheek planes meeting at the central prow ridge!
        if sname == "chavin_lanzon_granite" and math.hypot(fc.x - lz_cx, fc.y - lz_cy) < 1.6 and az < 0.70:
            if n.x >= 0.35 and fc.z < 15.95:
                span_m = 1.08
                for loop in f.loops:
                    co = loop.vert.co
                    # Unwrap symmetrically from central East prow (y=0, x=max) along angled cheek distance
                    dx_p = max(0.0, (lz_cx + 0.45) - co.x)
                    dy_p = co.y - lz_cy
                    arc = math.copysign(math.hypot(dx_p, dy_p), dy_p)
                    u = 0.5 + arc / span_m
                    v = 0.5 + (co.z - 14.78) / span_m
                    loop[uv_layer].uv = (u, v)
                continue
            # Side/back facets of the Lanzón prism use clean isotropic world box projection (zero +-pi wrap!)
            sc_lz = 0.65
            for loop in f.loops:
                co = loop.vert.co
                if ax >= ay:
                    u, v = co.y * sc_lz, co.z * sc_lz
                else:
                    u, v = co.x * sc_lz, co.z * sc_lz
                loop[uv_layer].uv = (u, v)
            continue

        # 2. Scroll-slice Circular Plaza carved orthostats (cylindrical arc length ONLY on radial inner/outer wall faces!)
        if sname == "chavin_circular_orthostat" and az < 0.65:
            f_ang = math.atan2(fc.y - cp_cy, fc.x - cp_cx)
            rx, ry = math.cos(f_ang), math.sin(f_ang)
            if abs(n.x * rx + n.y * ry) >= 0.60:
                tx, ty = -ry, rx
                r_ref = 10.75
                u_base = (f_ang * r_ref) / cp_h  # Exact isotropic scale matching vertical 1/cp_h!
                for loop in f.loops:
                    co = loop.vert.co
                    du = ((co.x - fc.x) * tx + (co.y - fc.y) * ty) / cp_h
                    v = (co.z - cp_z0) / cp_h
                    loop[uv_layer].uv = (u_base + du, v)
                continue

        # 3. Periodic-module world-space box projection (isotropic scale, zero aspect stretch!)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * sc, co.y * sc
            elif ax >= ay:
                u, v = co.y * sc, co.z * sc
            else:
                u, v = co.x * sc, co.z * sc
            loop[uv_layer].uv = (u, v)


def _bake_bvh_cavity_ao(
    bm: bmesh.types.BMesh,
    *,
    ray_samples: int = 18,
    ray_dist: float = 2.2,
    ao_strength: float = 0.62,
    edge_boost: float = 0.14,
) -> tuple[float, float]:
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    hemi = _hemi(ray_samples)

    zs = [v.co.z for v in bm.verts]
    z_min = min(zs) if zs else 0.0
    z_span = max(0.5, (max(zs) - z_min) if zs else 1.0)

    vert_edge_hi: list[float] = []
    for v in bm.verts:
        hi = 0.0
        for e in v.link_edges:
            if len(e.link_faces) == 2:
                ang = e.calc_face_angle(0.0)
                if ang > 0.35:
                    f0, f1 = e.link_faces[0], e.link_faces[1]
                    if f0.normal.dot(f1.calc_center_median() - f0.calc_center_median()) < 0.0:
                        hi = max(hi, min(1.0, (ang - 0.35) / 1.1))
        vert_edge_hi.append(hi)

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
        origin = v.co + n * 0.015
        occ = 0.0
        for d_loc in hemi:
            d_w = t1 * d_loc.x + t2 * d_loc.y + n * d_loc.z
            hit, _hn, _idx, dist = bvh.ray_cast(origin, d_w, ray_dist)
            if hit is not None and dist > 0.005:
                occ += 1.0 - (dist / ray_dist) * 0.65
        ao = max(0.20, 1.0 - (occ / len(hemi)) * ao_strength)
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
            grad = 0.86 + 0.14 * uz
            val = max(0.20, min(1.0, vert_ao[vi] * grad + vert_edge_hi[vi] * edge_boost))
            min_v = min(min_v, val)
            max_v = max(max_v, val)
            loop[col_layer] = (val, val, val, 1.0)
    return min_v, max_v


def condition_module(in_glb: Path, out_glb: Path, manifest: dict, *, emit_collision: bool = True, ray_dist: float = 2.2) -> dict:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_glb))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert meshes, f"No meshes found in {in_glb}"

    # Capture per-part AABB collision boxes BEFORE joining into 1 consolidated mesh!
    col_boxes = []
    if emit_collision:
        for o in meshes:
            corners = [o.matrix_world @ Vector(c) for c in o.bound_box]
            xs, ys, zs = [p.x for p in corners], [p.y for p in corners], [p.z for p in corners]
            dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
            if dx > 0.05 and dy > 0.05 and dz > 0.05:
                col_boxes.append({
                    "name": o.name,
                    "center": [round(0.5 * (min(xs) + max(xs)), 3), round(0.5 * (min(ys) + max(ys)), 3), round(0.5 * (min(zs) + max(zs)), 3)],
                    "size": [round(dx, 3), round(dy, 3), round(dz, 3)],
                })

    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = out_glb.stem

    # Append dedicated horizontal ground/deck material slots on exterior/cutaway modules (normal-split n_z > 0.85!)
    slot_names = [m.name if m is not None else "" for m in obj.data.materials]
    add_horiz_slots = ("chavin_ashlar_warm" in slot_names) or ("chavin_plaza_sandstone" in slot_names)
    if add_horiz_slots:
        for extra_s in ("chavin_plaza_mayor_turf", "chavin_circular_plaza_turf", "chavin_terrace_compacted_fill"):
            if extra_s not in slot_names:
                obj.data.materials.append(bpy.data.materials.new(name=extra_s))
                slot_names.append(extra_s)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    verts_before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    verts_after = len(bm.verts)
    sharp_rad = math.radians(34.0)
    for e in bm.edges:
        e.smooth = not (len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= sharp_rad)

    # Normal-based horizontal surface stratification (n.z > 0.85): prevent vertical wall bricks on plazas & temple roofs!
    if add_horiz_slots:
        bm.normal_update()
        idx_pm_turf = slot_names.index("chavin_plaza_mayor_turf")
        idx_cp_turf = slot_names.index("chavin_circular_plaza_turf")
        idx_roof_fill = slot_names.index("chavin_terrace_compacted_fill")
        reassigned = 0
        for f in bm.faces:
            if f.normal.z <= 0.85:
                continue
            sname = slot_names[f.material_index] if f.material_index < len(slot_names) else ""
            if sname not in ("chavin_ashlar_warm", "chavin_ashlar_dark", "chavin_plaza_sandstone"):
                continue
            fc = f.calc_center_median()
            area = f.calc_area()
            # 1. Circular Plaza sunken turf floor (0.36 deg grade, #696246 + sandstone flagstone peeks)
            if math.hypot(fc.x - 44.12, fc.y) <= 10.6 and fc.z < 8.4:
                f.material_index = idx_cp_turf
                reassigned += 1
            # 2. Plaza Mayor sunken court & outer grassy aprons (1.06 deg grade, #61703d) — preserve narrow stair treads (area < 2.2)
            elif fc.x >= 96.0 and -108.0 <= fc.y <= -14.0 and fc.z < 4.5 and area >= 2.2:
                f.material_index = idx_pm_turf
                reassigned += 1
            # 3. Elevated monument roofs & horizontal terrace decks -> compacted clay-gravel & flagstone capping fill!
            elif fc.z >= 4.5 and area >= 2.0:
                f.material_index = idx_roof_fill
                reassigned += 1
        print(f"  [Normal-Split n_z>0.85] Reassigned {reassigned} horizontal plaza/roof faces -> empirical turf & terrace fill")

    _apply_chavin_zone_uvs(bm, slot_names, manifest)
    ao_min, ao_max = _bake_bvh_cavity_ao(bm, ray_samples=18, ray_dist=ray_dist)

    bm.to_mesh(obj.data)
    bm.free()
    finalize_active_color_attribute(obj.data, "COLOR_0")

    # Replace all material slots in-place with packed PBR textures & strict OpenGL3 metallic <= 0.62
    for idx, sname in enumerate(slot_names):
        _configure_material_inplace(obj, idx, sname, manifest.get(sname))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=False,
        export_apply=True,
        export_normals=True,
        export_tangents=True,
        export_texcoords=True,
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=False,
        export_materials="EXPORT",
    )

    if emit_collision:
        col_path = out_glb.with_name(f"{out_glb.stem}_col.json")
        col_path.write_text(json.dumps({"source_glb": out_glb.name, "box_count": len(col_boxes), "boxes": col_boxes}, indent=2) + "\n", encoding="utf-8")

    tris = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
    rec = {
        "in_glb": in_glb.name,
        "out_glb": out_glb.name,
        "in_nodes": len(meshes),
        "verts_welded": f"{verts_before}->{verts_after}",
        "tris": tris,
        "materials": len(slot_names),
        "ao_range": [round(ao_min, 3), round(ao_max, 3)],
        "collision_boxes": len(col_boxes),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[Conditioned] {rec}")
    return rec


def main() -> None:
    manifest = json.loads(TEX_MANIFEST.read_text(encoding="utf-8"))
    results = [
        condition_module(FORMA_DIR / "chavin_v2_above_ground.glb", OUT_DIR / "chavin_v3_above_ground_textured.glb", manifest, emit_collision=True, ray_dist=3.0),
        condition_module(FORMA_DIR / "chavin_v2_subterranean_galleries.glb", OUT_DIR / "chavin_v3_subterranean_textured.glb", manifest, emit_collision=True, ray_dist=1.8),
        condition_module(FORMA_DIR / "chavin_v2_master_cutaway.glb", OUT_DIR / "chavin_v3_cutaway_textured.glb", manifest, emit_collision=False, ray_dist=2.4),
    ]
    (OUT_DIR / "conditioning_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 3c Done] Conditioned {len(results)} Chavín V3 GLBs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
