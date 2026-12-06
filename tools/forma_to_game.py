"""Headless Blender 5.3 Forma-GLB -> Game-Ready GLB Conditioner (`tools/forma_to_game.py`).

Subject-agnostic tool that bridges Forma 0.4+'s pure-Rust manifold geometry
into real-time game engines (Godot 4 `gl_compatibility`, Beelink SER5 / iGPU, etc.):
  1. Imports a multi-node Forma `.glb` and consolidates it into a single multi-material mesh
     (massive draw-call reduction while preserving all material slots).
  2. Welds split triangle vertices (`bmesh.ops.remove_doubles`, default `dist=1e-4`) —
     mandatory because Forma exports unshared face-corner vertices (`verts == 3 * tris`).
  3. Marks crisp sharp edges by dihedral angle (`--sharp-deg`, default `34°`) and optionally
     decimates to a strict triangle budget (`--max-tris`) while preserving silhouette & bevels.
  4. Generates distortion-free world-space box-projected UVs (`TEXCOORD_0`) at `--uv-scale`
     tiles/meter (zero triplanar shader overhead).
  5. Bakes BVHTree hemisphere Cavity-AO + convex dihedral bevel edge-highlights + vertical
     grounding gradient into `COLOR_0` vertex colors (zero extra runtime VRAM/SSAO cost!).
  6. Caps high PBR metallic values (`--max-metallic`, default `0.62`) for OpenGL 3 /
     `gl_compatibility` targets without IBL reflection probes (prevents greenish-silver
     dark-sky mirror reflections on gold/bronze!), replacing materials **in-place** so
     per-face `material_index` assignments are never wiped.
  7. Emits simplified AABB collision boxes (`<stem>_col.json`) alongside the conditioned `.glb`.

Usage:
    blender -b --factory-startup --gpu-backend opengl -noaudio \
        --python tools/forma_to_game.py -- \
        --in asset_lod0.glb --out asset_game.glb \
        --max-tris 4200 --uv-scale 0.28 --max-metallic 0.62
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vgm_core import forma_engine as F  # noqa: E402


def finalize_active_color_attribute(mesh: bpy.types.Mesh, name: str = "COLOR_0") -> None:
    """Keep `name` as the sole active & render color attribute on `mesh` before glTF export.

    Blender's `bm.to_mesh()` leaves `active_color_index == -1` and `render_color_index == -1`.
    If left unset (or combined with `export_vertex_color='MATERIAL'` + `export_all_vertex_colors=True`),
    Blender's glTF 2.0 exporter synthesizes a flat-white `COLOR_0` and demotes the baked AO to `COLOR_1`.
    """
    for attr in list(mesh.color_attributes):
        if attr.name != name:
            mesh.color_attributes.remove(attr)
    idx = mesh.color_attributes.find(name)
    if idx < 0:
        raise RuntimeError(f"Expected color attribute {name!r} on mesh {mesh.name!r}, found {[a.name for a in mesh.color_attributes]}")
    mesh.color_attributes.active_color_index = idx
    mesh.color_attributes.render_color_index = idx
    mesh.update()


def _fibonacci_hemisphere(n: int = 18) -> list[Vector]:
    dirs: list[Vector] = []
    golden = 2.399963229728653
    for i in range(n):
        u = (i + 0.5) / n
        z = math.sqrt(0.12 + 0.88 * u)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = i * golden
        dirs.append(Vector((r * math.cos(th), r * math.sin(th), z)).normalized())
    return dirs


def _apply_world_box_uvs(bm: bmesh.types.BMesh, uv_scale: float) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * uv_scale, co.y * uv_scale
            elif ax >= ay:
                u, v = co.y * uv_scale, co.z * uv_scale
            else:
                u, v = co.x * uv_scale, co.z * uv_scale
            loop[uv_layer].uv = (u, v)


def _bake_bvh_cavity_ao(
    bm: bmesh.types.BMesh,
    *,
    ray_samples: int = 18,
    ray_dist: float = 0.85,
    ao_strength: float = 0.58,
    edge_boost: float = 0.14,
) -> tuple[float, float]:
    """Bake real BVHTree hemisphere Cavity-AO + convex edge highlight into linear COLOR_0."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    hemi = _fibonacci_hemisphere(ray_samples)

    zs = [v.co.z for v in bm.verts]
    z_min = min(zs) if zs else 0.0
    z_span = max(0.25, (max(zs) - z_min) if zs else 1.0)

    # Convex dihedral bevel edge-highlight per vertex
    vert_edge_hi: list[float] = []
    for v in bm.verts:
        hi = 0.0
        for e in v.link_edges:
            if len(e.link_faces) == 2:
                ang = e.calc_face_angle(0.0)
                if ang > 0.35:
                    f0, f1 = e.link_faces[0], e.link_faces[1]
                    c_delta = f1.calc_center_median() - f0.calc_center_median()
                    if f0.normal.dot(c_delta) < 0.0:  # convex ridge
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
        origin = v.co + n * 0.008
        occ = 0.0
        for d_loc in hemi:
            d_w = t1 * d_loc.x + t2 * d_loc.y + n * d_loc.z
            hit, _hn, _idx, dist = bvh.ray_cast(origin, d_w, ray_dist)
            if hit is not None and dist > 0.003:
                occ += 1.0 - (dist / ray_dist) * 0.65
        ao = max(0.18, 1.0 - (occ / len(hemi)) * ao_strength)
        vert_ao.append(ao)

    # Clear any stray pre-existing color layers and create linear FLOAT_COLOR `COLOR_0`
    # (FLOAT_COLOR exports exact linear AO values to glTF without BYTE_COLOR sRGB->linear crush)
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
            grad = 0.84 + 0.16 * uz
            val = vert_ao[vi] * grad + vert_edge_hi[vi] * edge_boost
            val = max(0.18, min(1.18, val))
            min_v = min(min_v, val)
            max_v = max(max_v, val)
            c = min(1.0, val)
            loop[col_layer] = (c, c, c, 1.0)
    return min_v, max_v


def replace_material_slot_inplace(obj: bpy.types.Object, slot_idx: int, new_name: str) -> bpy.types.Material:
    """Safely replace a Blender material slot in-place without triggering `.001` auto-suffix collisions."""
    old_m = obj.data.materials[slot_idx]
    if old_m is not None and old_m.name == new_name:
        old_m.name = f"__replaced_{new_name}_{slot_idx}"
    existing = bpy.data.materials.get(new_name)
    if existing is not None and existing != old_m:
        existing.name = f"__stale_{new_name}_{slot_idx}"
    new_m = bpy.data.materials.new(name=new_name)
    new_m.use_nodes = True
    obj.data.materials[slot_idx] = new_m
    return new_m


def _cap_gl_compat_materials(obj: bpy.types.Object, max_metallic: float) -> int:
    """In-place material conditioning: never clears material slots (preserves face material_index!)."""
    capped = 0
    for i, mat in enumerate(obj.data.materials):
        if mat is None or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                m_in = node.inputs.get("Metallic")
                if m_in is not None and not m_in.is_linked and m_in.default_value > max_metallic:
                    m_in.default_value = float(max_metallic)
                    r_in = node.inputs.get("Roughness")
                    if r_in is not None and not r_in.is_linked and r_in.default_value < 0.26:
                        r_in.default_value = 0.28
                    capped += 1
    return capped


def condition_glb(
    in_glb: Path,
    out_glb: Path,
    *,
    max_tris: int = 4500,
    uv_scale: float = 0.28,
    weld_dist: float = 1e-4,
    sharp_deg: float = 34.0,
    max_metallic: float = 0.62,
    ao_rays: int = 18,
    emit_collision: bool = True,
) -> dict:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_glb))

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No meshes found in {in_glb}")
    in_nodes = len(meshes)

    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = out_glb.stem

    # 1. Weld split Forma vertices & mark crisp sharp dihedral edges
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    verts_before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld_dist)
    verts_after = len(bm.verts)
    sharp_rad = math.radians(sharp_deg)
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) >= sharp_rad:
            e.smooth = False
        else:
            e.smooth = True
    bm.to_mesh(obj.data)
    bm.free()

    tris_before = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
    if max_tris > 0 and tris_before > max_tris:
        dec = obj.modifiers.new("BudgetDecimate", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.05, float(max_tris) / float(tris_before))
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)

    # 2. World-scale Box UVs + BVHTree Cavity-AO & Bevel Edge Highlights in linear COLOR_0
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    _apply_world_box_uvs(bm, uv_scale)
    ao_min, ao_max = _bake_bvh_cavity_ao(bm, ray_samples=ao_rays)
    bm.to_mesh(obj.data)
    bm.free()
    finalize_active_color_attribute(obj.data, "COLOR_0")

    # 3. In-place OpenGL 3 / gl_compatibility metallic safety cap
    capped_mats = _cap_gl_compat_materials(obj, max_metallic)

    # 4. Simplified AABB collision box spec
    bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    bmin = Vector((min(p.x for p in bb), min(p.y for p in bb), min(p.z for p in bb)))
    bmax = Vector((max(p.x for p in bb), max(p.y for p in bb), max(p.z for p in bb)))
    size = bmax - bmin
    center = (bmin + bmax) * 0.5

    out_glb.parent.mkdir(parents=True, exist_ok=True)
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

    # Post-export glTF QA gate: guarantee baked AO landed in COLOR_0 with zero stray COLOR_1!
    vcols = F.inspect_glb_vertex_colors(out_glb)
    if "COLOR_0" not in vcols:
        raise RuntimeError(f"Exported GLB {out_glb} is missing COLOR_0 (found {sorted(vcols.keys())})")
    if "COLOR_1" in vcols:
        raise RuntimeError(f"Exported GLB {out_glb} emitted unintended COLOR_1 alongside COLOR_0: {vcols}")

    tris_after = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
    report = {
        "in_glb": str(in_glb),
        "out_glb": str(out_glb),
        "in_nodes": in_nodes,
        "out_nodes": 1,
        "verts_before_weld": verts_before,
        "verts_after_weld": verts_after,
        "tris_before": tris_before,
        "tris_after": tris_after,
        "material_slots": [m.name for m in obj.data.materials if m is not None],
        "metallic_capped_slots": capped_mats,
        "ao_range": [round(ao_min, 3), round(ao_max, 3)],
        "exported_color_0": vcols["COLOR_0"],
        "aabb_size_m": [round(size.x, 3), round(size.y, 3), round(size.z, 3)],
        "aabb_center_m": [round(center.x, 3), round(center.y, 3), round(center.z, 3)],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if emit_collision:
        col_path = out_glb.with_name(f"{out_glb.stem}_col.json")
        col_path.write_text(json.dumps({
            "asset": out_glb.stem,
            "boxes": [{"center": report["aabb_center_m"], "size": report["aabb_size_m"]}],
        }, indent=2))
    return report


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Condition a Forma .glb into a welded, AO-baked game-ready .glb.")
    ap.add_argument("--in", dest="in_glb", required=True, help="Input Forma .glb path")
    ap.add_argument("--out", dest="out_glb", required=True, help="Output conditioned .glb path")
    ap.add_argument("--max-tris", type=int, default=4500, help="Target triangle ceiling (0 = skip decimate)")
    ap.add_argument("--uv-scale", type=float, default=0.28, help="World-space box UV tiles per meter")
    ap.add_argument("--weld-dist", type=float, default=1e-4, help="Vertex weld distance in meters")
    ap.add_argument("--sharp-deg", type=float, default=34.0, help="Dihedral sharp-edge threshold in degrees")
    ap.add_argument("--max-metallic", type=float, default=0.62, help="OpenGL 3 / gl_compatibility metallic cap")
    ap.add_argument("--ao-rays", type=int, default=18, help="Hemisphere BVH AO rays per vertex")
    ap.add_argument("--no-collision", action="store_true", help="Skip emitting *_col.json AABB spec")
    args = ap.parse_args(argv)

    rep = condition_glb(
        Path(args.in_glb),
        Path(args.out_glb),
        max_tris=args.max_tris,
        uv_scale=args.uv_scale,
        weld_dist=args.weld_dist,
        sharp_deg=args.sharp_deg,
        max_metallic=args.max_metallic,
        ao_rays=args.ao_rays,
        emit_collision=not args.no_collision,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
