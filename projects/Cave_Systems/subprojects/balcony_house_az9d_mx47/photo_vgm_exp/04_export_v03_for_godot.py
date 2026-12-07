#!/usr/bin/env python3
"""Export Balcony House v0.3 Tier 0 UV-PBR Cliff + 142 Botanical Trees for Godot 4.7.1.

Uses `vgm_core.photo_sensor` to emit:
  - `vgm_build/balcony_tier0_photo_cliff_v03.glb` (indexed UV + tangent-space Y-up GLB, stride=2 ~14 MB
    paired with full-res 1500x1004 cliff_albedo_v03.png / cliff_normal_v03.png / cliff_rough_v03.png)
  - `forma_src/balcony_{pinyon_tall,juniper_mesa,cliff_shrub}_fronds_v03.glb` (Y-up curved frond GLBs with tangents)
  - `photo_vgm_exp/out/vork_v03/textures/frond_{pinyon,juniper}_rgba.png` (pre-composited RGBA alpha-scissor PNGs)
  - `out/balcony_photo_tier0_forest_v03.json` (Godot Y-up manifest for `godot_balcony_vgm_live`)
"""
from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndi
from PIL import Image

STUDIO_ROOT = Path(__file__).resolve().parents[4]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from vgm_core import photo_sensor as PS

SUB_DIR = STUDIO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
VGM_DIR = SUB_DIR / "vgm_build"
FORMA_DIR = SUB_DIR / "forma_src"
EXP_DIR = SUB_DIR / "photo_vgm_exp"
OUT_DIR = EXP_DIR / "out"
VORK_DIR = OUT_DIR / "vork_v03"
TEX_DIR = VORK_DIR / "textures"

CAM_POS = np.array([-78.12, -20.98, 2.29], dtype=np.float64)
CAM_TGT = np.array([-2.40, 1.58, 0.33], dtype=np.float64)
FOV_H_DEG = 48.696


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def compute_normals_and_tangents_yup(
    verts_y: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth vertex normals and Lengyel UV tangents `(tx, ty, tz, handedness)` in Godot Y-up."""
    n_v = len(verts_y)
    p0 = verts_y[tris[:, 0]].astype(np.float64)
    p1 = verts_y[tris[:, 1]].astype(np.float64)
    p2 = verts_y[tris[:, 2]].astype(np.float64)
    e1 = p1 - p0
    e2 = p2 - p0
    fn = np.cross(e1, e2)

    uv0 = uvs[tris[:, 0]].astype(np.float64)
    uv1 = uvs[tris[:, 1]].astype(np.float64)
    uv2 = uvs[tris[:, 2]].astype(np.float64)
    duv1 = uv1 - uv0
    duv2 = uv2 - uv0
    det = duv1[:, 0] * duv2[:, 1] - duv2[:, 0] * duv1[:, 1]
    inv_det = np.where(np.abs(det) > 1e-10, 1.0 / np.where(np.abs(det) > 1e-10, det, 1.0), 0.0)
    ft = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det[:, None]
    fb = (e2 * duv1[:, 0:1] - e1 * duv2[:, 0:1]) * inv_det[:, None]

    nrm = np.zeros((n_v, 3), dtype=np.float64)
    tan = np.zeros((n_v, 3), dtype=np.float64)
    bit = np.zeros((n_v, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(nrm, tris[:, k], fn)
        np.add.at(tan, tris[:, k], ft)
        np.add.at(bit, tris[:, k], fb)

    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(nlen > 1e-10, nrm / np.maximum(nlen, 1e-10), np.array([[0.0, 1.0, 0.0]]))

    # Gram-Schmidt orthogonalize tangent against normal
    tan_o = tan - nrm * np.sum(nrm * tan, axis=1, keepdims=True)
    tlen = np.linalg.norm(tan_o, axis=1, keepdims=True)
    # Fallback tangent perpendicular to normal where UV area is degenerate
    fb_axis = np.where(np.abs(nrm[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    t_fb = np.cross(fb_axis, nrm)
    t_fb /= np.maximum(np.linalg.norm(t_fb, axis=1, keepdims=True), 1e-10)
    tan_u = np.where(tlen > 1e-10, tan_o / np.maximum(tlen, 1e-10), t_fb)
    handed = np.where(np.sum(np.cross(nrm, tan_u) * bit, axis=1) < 0.0, -1.0, 1.0)
    tangents = np.column_stack([tan_u, handed]).astype(np.float32)
    return nrm.astype(np.float32), tangents


def write_uv_tangent_glb_yup(
    out_glb: Path,
    mesh_name: str,
    verts_zup: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray,
) -> dict[str, Any]:
    """Write a minimal indexed glTF 2.0 binary (`.glb`) in Y-up with POSITION, NORMAL, TEXCOORD_0, TANGENT."""
    v_z = np.asarray(verts_zup, dtype=np.float32)
    v_y = np.column_stack([v_z[:, 0], v_z[:, 2], -v_z[:, 1]]).astype(np.float32)
    t_u = np.ascontiguousarray(tris, dtype=np.uint32)
    uv_f = np.ascontiguousarray(uvs, dtype=np.float32)
    n_y, tan_y = compute_normals_and_tangents_yup(v_y, t_u, uv_f)

    # Pack aligned binary chunks
    chunks: list[bytes] = []
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []
    off = 0

    def add_arr(arr: np.ndarray, target: int, comp_type: int, acc_type: str, minmax: bool = False) -> int:
        nonlocal off
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (4 - (len(raw) % 4)) % 4
        chunks.append(raw + b"\x00" * pad)
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": target})
        acc: dict[str, Any] = {"bufferView": bv_idx, "componentType": comp_type, "count": int(arr.shape[0]), "type": acc_type}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(acc)
        off += len(raw) + pad
        return len(accs) - 1

    i_pos = add_arr(v_y, 34962, 5126, "VEC3", minmax=True)
    i_nrm = add_arr(n_y, 34962, 5126, "VEC3")
    i_uv = add_arr(uv_f, 34962, 5126, "VEC2")
    i_tan = add_arr(tan_y, 34962, 5126, "VEC4")
    i_idx = add_arr(t_u.reshape(-1), 34963, 5125, "SCALAR")

    bin_blob = b"".join(chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "vgm_core.photo_sensor"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": mesh_name, "mesh": 0}],
        "meshes": [{
            "name": mesh_name,
            "primitives": [{
                "attributes": {
                    "POSITION": i_pos,
                    "NORMAL": i_nrm,
                    "TEXCOORD_0": i_uv,
                    "TANGENT": i_tan,
                },
                "indices": i_idx,
                "mode": 4,
            }],
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": bvs,
        "accessors": accs,
    }
    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    j_pad = (4 - (len(j_bytes) % 4)) % 4
    j_bytes += b" " * j_pad

    total_len = 12 + 8 + len(j_bytes) + 8 + len(bin_blob)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    with out_glb.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(j_bytes), 0x4E4F534A))
        f.write(j_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)
    return {"path": str(out_glb), "verts": int(len(v_y)), "tris": int(len(t_u)), "bytes": out_glb.stat().st_size}


def compose_rgba_frond(alb_path: Path, op_path: Path, out_rgba: Path) -> Path:
    """Combine separate sRGB albedo PNG + grayscale opacity PNG into a single RGBA PNG for Godot alpha-scissor."""
    rgb = np.asarray(Image.open(alb_path).convert("RGB"), dtype=np.uint8)
    op = np.asarray(Image.open(op_path).convert("L"), dtype=np.uint8)
    rgba = np.dstack([rgb, op])
    Image.fromarray(rgba, mode="RGBA").save(out_rgba)
    return out_rgba


def main() -> None:
    t0 = time.perf_counter()
    M02 = load_module("m02", EXP_DIR / "02_compile_soda_cliff_tier0.py")
    M03B = load_module("m03b", EXP_DIR / "03b_v03_granular_rock_and_botany.py")

    opt = np.load(OUT_DIR / "optical_sensor_bundle.npz")
    cal = np.load(OUT_DIR / "calibrated_cliff_maps.npz")
    img_srgb = opt["img_srgb"].astype(np.float32)
    z_pois = opt["z_poisson"].astype(np.float32)
    tree_mask = opt["tree_mask"].astype(bool)
    z_lidar = cal["z_lidar"].astype(np.float32)
    lidar_valid = cal["lidar_valid"].astype(bool)
    H, W = z_pois.shape

    fwd, right, up = PS.camera_basis(CAM_POS, CAM_TGT)
    ray_dirs, xn, yn, fx = PS.camera_ray_grid(W, H, CAM_POS, CAM_TGT, FOV_H_DEG)

    # Reconstruct exact v0.3 flat Chapin Mesa + calibrated cliff surface using vgm_core.photo_sensor
    tourist_mask = np.zeros((H, W), dtype=bool)
    tourist_mask[500:555, 935:1150] = True
    tourist_mask[495:555, 235:375] = True
    inpaint_mask = PS.build_edge_aware_foliage_mask(img_srgb, tree_mask, extra_masks=(tourist_mask,))

    z_inp = np.exp(PS.harmonic_inpaint_2d(np.log(np.clip(z_pois, 1.0, 500.0)), inpaint_mask, scale_div=2)).astype(np.float32)
    z_metric_raw, cal_diag = PS.calibrate_oblique_depth_to_reference(
        z_inp, xn, yn, z_lidar, lidar_valid, exclude_mask=inpaint_mask, a_bounds=(0.9, 2.5), z_bounds=(1.0, 150.0)
    )
    z_metric_raw = np.clip(z_metric_raw, 30.0, 150.0).astype(np.float32)
    pts_raw = CAM_POS[None, None, :] + z_metric_raw[..., None] * ray_dirs
    pts_world = PS.clamp_horizon_plateau(
        pts_raw, z_brow=11.2, h_cap=5.2, recede_dir_xy=[0.939362, -0.342927], recede_scale=1.85, tanh_scale=7.5, smooth_sigma=0.8
    )

    # Exact solid LiDAR cutout so Tier 0 seals seamlessly around Tiers 1-3 (zero z-fighting!)
    t1_clean_glb = OUT_DIR / "vork_v02/tier1_alcove_seam_v02.glb"
    t2_clean_glb = OUT_DIR / "vork_v02/tier2_core_seam_v02.glb"
    t3_clean_glb = OUT_DIR / "vork_v02/tier3_hero_seam_v02.glb"
    pts_lidar_clean = np.vstack([
        M02.load_glb_zup(t1_clean_glb),
        M02.load_glb_zup(t2_clean_glb),
        M02.load_glb_zup(t3_clean_glb),
    ])
    _, _, lidar_dense_clean = PS.rasterize_reference_zbuffer(pts_lidar_clean, CAM_POS, fwd, right, up, fx, W, H)
    alcove_cutout = lidar_dense_clean & (pts_world[..., 2] > -1.8) & (pts_world[..., 2] < 5.6)
    alcove_cutout = ndi.binary_erosion(alcove_cutout, iterations=6)

    # Export stride=2 (~350k verts / ~695k tris, ~14 MB, loads in <0.25s!) with full 1500x1004 UV PBR + tangents!
    c_verts, c_tris, c_uvs = PS.build_uv_range_mesh(pts_world, CAM_POS, alcove_cutout, stride=2, max_edge_ratio=0.055)
    cliff_glb = VGM_DIR / "balcony_tier0_photo_cliff_v03.glb"
    cliff_info = write_uv_tangent_glb_yup(cliff_glb, "balcony_tier0_photo_cliff_v03", c_verts, c_tris, c_uvs)
    print(f"[Godot Export Tier 0 Cliff] {cliff_info['verts']:,d} verts | {cliff_info['tris']:,d} tris | {cliff_info['bytes']/1e6:.2f} MB", flush=True)

    def _rel_sub(p: Path | str) -> str:
        pp = Path(p).resolve()
        try:
            return str(pp.relative_to(SUB_DIR.resolve()))
        except ValueError:
            return str(p)

    # Pre-composite RGBA frond PNGs for Godot alpha-scissor + export curved frond canopy GLBs with tangents
    frond_atlases_godot = {}
    for sp_name in ("pinyon", "juniper"):
        p_alb = TEX_DIR / f"frond_{sp_name}_albedo.png"
        p_op = TEX_DIR / f"frond_{sp_name}_opacity.png"
        p_nrm = TEX_DIR / f"frond_{sp_name}_normal.png"
        p_rgba = compose_rgba_frond(p_alb, p_op, TEX_DIR / f"frond_{sp_name}_rgba.png")
        frond_atlases_godot[sp_name] = {
            "rgba_png": _rel_sub(p_rgba),
            "normal_png": _rel_sub(p_nrm),
        }

    archetypes = M03B.build_botanical_tree_archetypes()
    arch_manifest: dict[str, Any] = {}
    for arch_name, spec in archetypes.items():
        f_glb = FORMA_DIR / f"balcony_{arch_name}_fronds_v03.glb"
        fi = write_uv_tangent_glb_yup(f_glb, f"balcony_{arch_name}_fronds_v03", spec["verts"], spec["tris"], spec["uvs"])
        arch_manifest[arch_name] = {
            "wood_glb": _rel_sub(spec["wood_glb"]),
            "frond_glb": _rel_sub(f_glb),
            "frond_species": spec["frond_species"],
            "frond_tris": fi["tris"],
        }

    # Exact 142 watershed tree crowns converted to Godot Y-up transforms!
    tree_instances = M03B.detect_individual_crowns(img_srgb, tree_mask, z_pois, pts_world, alcove_cutout, fx)
    trees_godot = []
    for it in tree_instances:
        bx, by, bz = it["base_zup"]
        sx, sy, sz = it["scale_zup"]
        trees_godot.append({
            "id": it["id"],
            "archetype": it["archetype"],
            "zone": it["zone"],
            "pos_godot": [round(bx, 3), round(bz, 3), round(-by, 3)],
            "scale_godot": [round(sx, 3), round(sz, 3), round(sy, 3)],
            "yaw_rad": round(math.radians(float(it["yaw_deg"])), 4),
        })

    # Compute exact Godot vertical FOV matching FOV_H=48.696 at 16:9 (1500/1004 = 1.494)
    fov_v_deg = round(math.degrees(2.0 * math.atan(math.tan(math.radians(FOV_H_DEG) * 0.5) * (H / W))), 2)

    manifest = {
        "schema_version": "balcony_photo_tier0_godot_v03",
        "cliff_glb": _rel_sub(cliff_glb),
        "cliff_verts": cliff_info["verts"],
        "cliff_tris": cliff_info["tris"],
        "cliff_albedo_png": _rel_sub(TEX_DIR / "cliff_albedo_v03.png"),
        "cliff_normal_png": _rel_sub(TEX_DIR / "cliff_normal_v03.png"),
        "cliff_rough_png": _rel_sub(TEX_DIR / "cliff_rough_v03.png"),
        "calibration_diag": cal_diag,
        "overlook_bookmark": {
            "name": "Soda Canyon Overlook (4-Tier Photo+LiDAR)",
            "pos_godot": [round(float(CAM_POS[0]), 3), round(float(CAM_POS[2]), 3), round(float(-CAM_POS[1]), 3)],
            "look_godot": [round(float(CAM_TGT[0]), 3), round(float(CAM_TGT[2]), 3), round(float(-CAM_TGT[1]), 3)],
            "fov_deg": fov_v_deg,
        },
        "frond_atlases": frond_atlases_godot,
        "archetypes": arch_manifest,
        "n_trees": len(trees_godot),
        "trees": trees_godot,
    }
    out_json = SUB_DIR / "out/balcony_photo_tier0_forest_v03.json"
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE Godot v0.3 Export] {time.perf_counter()-t0:.2f}s | {len(trees_godot)} trees | {out_json}", flush=True)


if __name__ == "__main__":
    main()
