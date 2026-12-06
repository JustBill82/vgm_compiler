"""Step 4 (Qin Tomb V2) — Headless Blender 5.3 Material, UV, BVH Cavity-AO & Texture Conditioner.

Imports `forma_src/digong_palace_v2.glb`, consolidates into 1 multi-material mesh,
welds Forma face-split vertices (`remove_doubles`), projects zone-calibrated world-scale
UVs:
  - `qin_kongxinzhuan_brick` -> exact 1.18 x 0.39 m Xianyang hollow pottery brick scale
  - `qin_hangtu_wall`        -> 1.20 m vertical lift scale (~10 cm compaction lifts)
  - `qin_xianyang_mural`     -> clean upright 5.2 m corridor register scale
  - `qin_astronomical_vault` -> centered 1:1 celestial dome projection across the central vault
  - `qin_bronze_casemate`    -> 2.0 m cast threshold plate scale
  - `qin_mercury_river`      -> 4.0 m laminar ripple flow scale
Bakes `BVHTree` hemisphere Cavity-AO (`ray_dist = 2.5 m`) + convex dihedral bevel highlights
into `COLOR_0`, binds all 6 procedural 1024x1024 albedo/normal/roughness/emissive maps
in-place with strict OpenGL3 `metallic <= 0.62`, and exports `conditioned_glb/digong_palace_v2_textured.glb`.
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

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "qin_tomb"
DEFAULT_IN_GLB = SUB_ROOT / "forma_src" / "digong_palace_v2.glb"
DEFAULT_OUT_GLB = SUB_ROOT / "conditioned_glb" / "digong_palace_v2_textured.glb"
TEX_MANIFEST = SUB_ROOT / "textures" / "texture_manifest.json"


def _hemi(n: int = 18) -> list[Vector]:
    golden = 2.399963229728653
    out = []
    for i in range(n):
        u = (i + 0.5) / n
        z = math.sqrt(0.12 + 0.88 * u)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = i * golden
        out.append(Vector((r * math.cos(th), r * math.sin(th), z)).normalized())
    return out


def load_image(path: str, *, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def make_textured_material(
    name: str,
    tex_entry: dict[str, str] | None,
    *,
    base_rgba: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.72,
    normal_strength: float = 1.0,
    emissive_strength: float = 0.0,
    emissive_rgba: tuple[float, float, float, float] | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Strict OpenGL3 metallic cap <= 0.62
    bsdf.inputs["Metallic"].default_value = min(0.62, max(0.0, float(metallic)))
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Base Color"].default_value = base_rgba
    # Dampen grazing Fresnel specular sheen on matte dry earth/clay so grazing angles never look wet!
    if "Specular IOR Level" in bsdf.inputs and metallic < 0.1 and roughness >= 0.75:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22

    if tex_entry:
        # Albedo texture
        if "albedo" in tex_entry:
            t_alb = nt.nodes.new("ShaderNodeTexImage")
            t_alb.image = load_image(tex_entry["albedo"], colorspace="sRGB")
            nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
        # Roughness texture (Non-Color)
        if "rough" in tex_entry:
            t_rgh = nt.nodes.new("ShaderNodeTexImage")
            t_rgh.image = load_image(tex_entry["rough"], colorspace="Non-Color")
            nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
        # Tangent-space Normal map (Non-Color)
        if "normal" in tex_entry:
            t_nrm = nt.nodes.new("ShaderNodeTexImage")
            t_nrm.image = load_image(tex_entry["normal"], colorspace="Non-Color")
            nrm_node = nt.nodes.new("ShaderNodeNormalMap")
            nrm_node.inputs["Strength"].default_value = float(normal_strength)
            nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
            nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])
        # Optional Emissive texture (Astronomical Star-Map Vault!)
        if "emissive" in tex_entry and emissive_strength > 0.0:
            t_emi = nt.nodes.new("ShaderNodeTexImage")
            t_emi.image = load_image(tex_entry["emissive"], colorspace="sRGB")
            nt.links.new(t_emi.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = float(emissive_strength)
    elif emissive_strength > 0.0 and emissive_rgba is not None:
        bsdf.inputs["Emission Color"].default_value = emissive_rgba
        bsdf.inputs["Emission Strength"].default_value = float(emissive_strength)

    return mat


def apply_zone_calibrated_uvs(bm: bmesh.types.BMesh, slot_names: list[str]) -> None:
    """Apply cardinality-aware isotropic world-scale UVs (`singleton_axial` | `scroll_slice` | `periodic_module`)."""
    uv_layer = bm.loops.layers.uv.verify()
    brick_idx = slot_names.index("qin_kongxinzhuan_brick") if "qin_kongxinzhuan_brick" in slot_names else 0
    lacquer_idx = slot_names.index("qin_imperial_lacquer") if "qin_imperial_lacquer" in slot_names else brick_idx

    # Exact mudao slope matching 03_build_qin_digong_v2_forma.py so sloped corridor murals have 1.00x zero-shear UVs!
    mudao_x0, mudao_z0 = 41.5, 0.24
    mudao_slope = (15.95 - 0.24) / (152.0 - 41.5)

    for f in bm.faces:
        sname = slot_names[f.material_index] if f.material_index < len(slot_names) else ""
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)

        # Singleton-axial cosmic ceiling: underside_only=True so exterior top roof slabs stay carved stone!
        if sname == "qin_astronomical_vault" and n.z > -0.5:
            f.material_index = brick_idx
            sname = "qin_kongxinzhuan_brick"

        # Remap thin top/bottom/end edge faces of flush mural strips to dark qi lacquer (eliminates 68x edge UV stretch!)
        if sname == "qin_xianyang_mural":
            if az > 0.50:
                f.material_index = lacquer_idx
                sname = "qin_imperial_lacquer"
            else:
                fc = f.calc_center_median()
                # North/south wall & mudao corridor murals face +/-Y (thin end caps face +/-X); East/West murals face +/-X (end caps face +/-Y)
                is_ns_mural = (abs(fc.y) > 22.0) or (abs(fc.x) > 41.6)
                if (is_ns_mural and ax > ay) or ((not is_ns_mural) and ay > ax):
                    f.material_index = lacquer_idx
                    sname = "qin_imperial_lacquer"

        for loop in f.loops:
            co = loop.vert.co
            if sname == "qin_astronomical_vault":
                # cardinality = "singleton_axial": ONE isotropic 76x50m (1.52:1) sky matching 3113x2048 texture -> 1.00x circles!
                u = (co.x + 4.0) / 76.0 + 0.5
                v = (co.y - 0.0) / 50.0 + 0.5
            elif sname == "qin_xianyang_mural":
                # cardinality = "scroll_slice": exact isotropic 4:1 scale (4096x1024 -> 20.0m x 5.0m = 1.00x stretch!)
                if abs(co.x) > 41.6:
                    # Sloped mudao corridor mural riding 1.1m above the smooth ramp!
                    z_base = mudao_z0 + max(0.0, abs(co.x) - mudao_x0) * mudao_slope + 1.1
                    u = (co.x + 40.0) / 20.0
                    v = (co.z - z_base) / 5.0
                elif ay >= ax:
                    # North/south inner chamber flush plaster register (z = 2.7..7.7m)
                    u = (co.x + 40.0) / 20.0
                    v = (co.z - 2.7) / 5.0
                else:
                    # East/west inner chamber flush plaster registers (offset into fresh scroll slice)
                    u = 0.35 + (co.y + 24.0) / 20.0
                    v = (co.z - 2.7) / 5.0
            elif sname == "qin_kongxinzhuan_brick":
                # cardinality = "periodic_module": exact 1.18 x 0.39 m (3 courses = 1.17 m) Xianyang hollow bricks!
                su, sv = 1.0 / 1.18, 1.0 / 1.17
                if az >= ax and az >= ay:
                    u, v = co.x * su, co.y * sv
                elif ax >= ay:
                    u, v = co.y * su, co.z * sv
                else:
                    u, v = co.x * su, co.z * sv
            elif sname == "qin_hangtu_wall":
                # cardinality = "periodic_module": 12 horizontal compaction lifts per 1.20m -> 10 cm lifts!
                sc = 1.0 / 1.20
                if az >= ax and az >= ay:
                    u, v = co.x * sc, co.y * sc
                elif ax >= ay:
                    u, v = co.y * sc, co.z * sc
                else:
                    u, v = co.x * sc, co.z * sc
            elif sname == "qin_mercury_river":
                u, v = co.x * 0.22, co.y * 0.22
            elif sname == "qin_bronze_casemate":
                sc = 0.45
                if az >= ax and az >= ay:
                    u, v = co.x * sc, co.y * sc
                elif ax >= ay:
                    u, v = co.y * sc, co.z * sc
                else:
                    u, v = co.x * sc, co.z * sc
            else:
                sc = 0.25
                if az >= ax and az >= ay:
                    u, v = co.x * sc, co.y * sc
                elif ax >= ay:
                    u, v = co.y * sc, co.z * sc
                else:
                    u, v = co.x * sc, co.z * sc
            loop[uv_layer].uv = (u, v)


def bake_bvh_cavity_ao(bm: bmesh.types.BMesh, ray_dist: float = 2.5) -> tuple[float, float]:
    """Bake real BVHTree hemisphere Cavity-AO (ray_dist=2.5m) + convex dihedral bevel highlight into COLOR_0."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    hemi = _hemi(18)

    vert_edge = []
    for v in bm.verts:
        conv = 0.0
        for e in v.link_edges:
            if len(e.link_faces) == 2:
                ang = e.calc_face_angle_signed(0.0)
                if ang > 0.22:
                    conv = max(conv, min(1.0, (ang - 0.22) / 1.15))
        vert_edge.append(conv)

    v_ao = []
    for v in bm.verts:
        vn = v.normal.normalized() if v.normal.length > 1e-6 else Vector((0, 0, 1))
        up = Vector((0, 0, 1)) if abs(vn.z) < 0.9 else Vector((1, 0, 0))
        t1 = vn.cross(up).normalized()
        t2 = vn.cross(t1).normalized()
        orig = v.co + vn * 0.015
        hits = 0
        for d in hemi:
            wd = (t1 * d.x + t2 * d.y + vn * d.z).normalized()
            loc, _, _, _ = bvh.ray_cast(orig, wd, ray_dist)
            if loc is not None:
                hits += 1
        ao = 1.0 - 0.56 * (hits / len(hemi))
        val = max(0.32, min(1.08, ao + 0.14 * vert_edge[v.index]))
        v_ao.append(val)

    col_layer = bm.loops.layers.color.verify()
    for f in bm.faces:
        for loop in f.loops:
            c = min(1.0, v_ao[loop.vert.index])
            loop[col_layer] = (c, c, c, 1.0)
    return min(v_ao), max(v_ao)


def main() -> None:
    t0 = time.perf_counter()
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_glb", default=str(DEFAULT_IN_GLB))
    ap.add_argument("--out", dest="out_glb", default=str(DEFAULT_OUT_GLB))
    args = ap.parse_args(argv)
    in_glb = Path(args.in_glb)
    out_glb = Path(args.out_glb)

    manifest = json.loads(TEX_MANIFEST.read_text(encoding="utf-8"))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_glb))

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    slot_names = [m.name if m else "" for m in obj.data.materials]
    print(f"[Joined] {len(meshes)} nodes -> 1 mesh | slots={slot_names}")

    # Weld split Forma vertices, project archaeological world-scale UVs, bake BVH Cavity-AO (ray_dist=2.5m)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    v_before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bm.normal_update()
    v_after = len(bm.verts)
    apply_zone_calibrated_uvs(bm, slot_names)
    ao_lo, ao_hi = bake_bvh_cavity_ao(bm, ray_dist=2.5)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    # Replace material slots IN-PLACE (never .clear()!) with full procedural PBR textures
    slot_config = {
        "qin_hangtu_wall":        (manifest["hangtu_rammed_earth"], (0.48, 0.40, 0.30, 1.0), 0.00, 0.90, 1.25, 0.0, None),
        "qin_gravel_mudao":       (manifest["gravel_mudao"], (0.42, 0.39, 0.34, 1.0), 0.00, 0.92, 1.45, 0.0, None),
        "qin_qinggaoni_silt":     (manifest["hangtu_rammed_earth"], (0.29, 0.34, 0.36, 1.0), 0.00, 0.88, 0.85, 0.0, None),
        "qin_xianyang_mural":     (manifest["xianyang_mural_frieze"], (0.86, 0.82, 0.74, 1.0), 0.00, 0.86, 0.85, 0.0, None),
        "qin_kongxinzhuan_brick": (manifest["kongxinzhuan_brick"], (0.35, 0.36, 0.37, 1.0), 0.00, 0.88, 1.50, 0.0, None),
        "qin_bronze_casemate":    (manifest["bronze_patina_casemate"], (0.36, 0.33, 0.21, 1.0), 0.62, 0.34, 1.10, 0.0, None),
        "qin_mercury_river":      (manifest["mercury_ripple"], (0.81, 0.85, 0.89, 1.0), 0.62, 0.04, 0.55, 0.0, None),
        "qin_astronomical_vault": (manifest["astronomical_vault"], (0.06, 0.09, 0.14, 1.0), 0.00, 0.80, 0.60, 1.6, None),
        "qin_imperial_lacquer":   (None, (0.29, 0.09, 0.08, 1.0), 0.05, 0.32, 0.0, 0.0, None),
        "qin_burial_jade":        (None, (0.18, 0.44, 0.37, 1.0), 0.04, 0.24, 0.0, 0.0, None),
        "qin_renyu_flame":        (None, (1.00, 0.38, 0.06, 1.0), 0.00, 0.14, 0.0, 2.2, (1.00, 0.36, 0.05, 1.0)),
        "qin_constellation_pearl":(None, (0.96, 0.89, 0.74, 1.0), 0.06, 0.15, 0.0, 1.15, (0.95, 0.86, 0.68, 1.0)),
    }
    for i, sname in enumerate(slot_names):
        cfg = slot_config.get(sname)
        if cfg is None:
            continue
        old_m = obj.data.materials[i]
        if old_m is not None:
            old_m.name = f"__old_{sname}_{i}"
        tex_e, rgba, met, rgh, nstr, estr, ergba = cfg
        obj.data.materials[i] = make_textured_material(
            sname, tex_e, base_rgba=rgba, metallic=met, roughness=rgh,
            normal_strength=nstr, emissive_strength=estr, emissive_rgba=ergba,
        )

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_attributes=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    print(
        f"[Qin V2 Blender Done] verts {v_before}->{v_after} | AO=[{ao_lo:.3f},{ao_hi:.3f}] | "
        f"GLB={out_glb.stat().st_size / 1e6:.2f} MB in {time.perf_counter()-t0:.2f}s -> {out_glb}"
    )


if __name__ == "__main__":
    main()
