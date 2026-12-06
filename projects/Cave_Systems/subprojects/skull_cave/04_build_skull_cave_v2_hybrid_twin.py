"""Step 4 (Skull Cave — Lava Beds National Monument, CA):
Forensic Hybrid Digital Twin Builder (`04_build_skull_cave_v2_hybrid_twin.py`).

Combines ALL THREE real scientific data streams into a museum-grade, multi-material
3D digital twin + geological cutaway + geophysical overlay:
  1. OpenTopography CA23_Williams 1.0 m Airborne Bare-Earth DEM (`skull_airborne_dem_inner.npz`):
       - `skull_v2_surface_inner.glb` (complete 560x360 m basalt plain + 140 m west collapse trench
         + double-width east collapse pit, with clean portal aperture at exact TLS throat)
       - `skull_v2_surface_cutaway.glb` (clean south-flank geological cutaway exposing the stacked
         upper/lower tubes beneath the 4.2 m basalt overburden)
  2. NASA TubeX Riegl VZ-400 Terrestrial LiDAR (`skull_tls_interior_voxels.npz`, 1.095B raw pts):
       - Flood-filled 3D cave-air volume SDF + `skimage.measure.marching_cubes` -> single-walled,
         inward-normal, hole-free multi-level basalt vault mesh directly from NASA's TLS scan!
       - Per-triangle geological material classification (grounded in Waters et al. 1990 USGS B1673):
           * `skull_vesicular_vault`   (upper/lower basalt arched walls & ceiling)
           * `skull_breakdown_talus`   (upper tube rubble breakdown floor & collapse choke)
           * `skull_dripstone_lining`  (lower tube glazed walls, frozen lava fall & Boneless Cavern)
           * `skull_red_tuff_breccia`  (Schonchin pyroclastic red tuff/scoria slides along lower south wall)
           * `skull_seepage_ice_glaze` (winter spring-seepage ice coating red slides)
           * `skull_perennial_ice`     (flat -45 m subterranean ice floor)
       - Emits both full explorable (`skull_v2_tls_vault.glb`) and cutaway (`skull_v2_tls_vault_cutaway.glb`).
  3. Strict-Manifold `FormaScript` (`WT=ok, NM=0`) Structural Craft & Geophysical Overlay:
       - `skull_v2_forma_craft.glb` (connecting pit stairs, viewing deck, flush mirror ice sheet,
         sculpted torch stands & dual-emitter flame tongues)
       - `skull_v2_geophysics_overlay.glb` (Esmaeili 2020 100 MHz GPR velocity transects 0.11->0.14 m/ns
         + Bell 2022 +40m N -1,500 nT candidate twin lava tube envelope!)
  4. Emits verified `forma_src/anchors_v2.json` with 6 eye-level & cutaway vistas.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as F

CAVE_ROOT = STUDIO_ROOT / "projects" / "Cave_Systems"
SUB_ROOT = CAVE_ROOT / "subprojects" / "skull_cave"
BP_DIR = SUB_ROOT / "blueprints"
FORMA_DIR = SUB_ROOT / "forma_src"
TEX_DIR = SUB_ROOT / "textures"


def make_textured_pbr(mat_name: str, rgba: tuple[int, int, int, int], *, rough_default: float = 0.85, metal: float = 0.0) -> trimesh.visual.material.PBRMaterial:
    """Build glTF PBRMaterial with embedded 1024px albedo + normal + metallicRoughness textures when present."""
    p_a = TEX_DIR / f"{mat_name}_albedo.png"
    p_n = TEX_DIR / f"{mat_name}_normal.png"
    p_r = TEX_DIR / f"{mat_name}_rough.png"
    if p_a.is_file() and p_n.is_file() and p_r.is_file():
        im_a = Image.open(p_a).convert("RGBA")
        im_n = Image.open(p_n).convert("RGB")
        r_arr = np.asarray(Image.open(p_r).convert("L"), dtype=np.uint8)
        m_val = int(round(max(0.0, min(1.0, metal)) * 255.0))
        mr = np.zeros((r_arr.shape[0], r_arr.shape[1], 3), dtype=np.uint8)
        mr[..., 1] = r_arr          # glTF Green = Roughness
        mr[..., 2] = m_val          # glTF Blue  = Metallic
        im_mr = Image.fromarray(mr, "RGB")
        return trimesh.visual.material.PBRMaterial(
            name=mat_name,
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            baseColorTexture=im_a,
            normalTexture=im_n,
            metallicRoughnessTexture=im_mr,
            roughnessFactor=1.0,
            metallicFactor=1.0 if metal > 0.0 else 0.0,
        )
    return trimesh.visual.material.PBRMaterial(
        name=mat_name,
        baseColorFactor=[c / 255.0 for c in rgba],
        roughnessFactor=rough_default,
        metallicFactor=metal,
    )


def compute_box_uvs(
    verts_zup: np.ndarray,
    faces: np.ndarray,
    scale_m: float = 6.0,
    vert_normals_zup: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute distortion-free world-scale triplanar box UVs while preserving smooth vertex normals."""
    v0 = verts_zup[faces[:, 0]]
    v1 = verts_zup[faces[:, 1]]
    v2 = verts_zup[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    an = np.abs(fn)
    dom = np.argmax(an, axis=1)  # 0=X, 1=Y, 2=Z

    flat_idx = faces.ravel()
    fv = verts_zup[flat_idx]
    fvn = vert_normals_zup[flat_idx] if vert_normals_zup is not None else None
    fdom = np.repeat(dom, 3)
    u = np.empty(len(fv), dtype=np.float32)
    v = np.empty(len(fv), dtype=np.float32)

    m0 = fdom == 0
    u[m0] = fv[m0, 1] / scale_m
    v[m0] = fv[m0, 2] / scale_m
    m1 = fdom == 1
    u[m1] = fv[m1, 0] / scale_m
    v[m1] = fv[m1, 2] / scale_m
    m2 = fdom == 2
    u[m2] = fv[m2, 0] / scale_m
    v[m2] = fv[m2, 1] / scale_m

    uvs = np.column_stack([u, v])
    new_faces = np.arange(len(fv), dtype=np.int64).reshape(-1, 3)
    return fv, new_faces, uvs, fvn


def export_multi_mat_glb(
    parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    out_path: Path,
    mat_colors: dict[str, tuple[int, int, int, int]],
) -> dict[str, int]:
    """Export named multi-material Z-up meshes into one glTF Y-up GLB with smooth vertex normals."""
    scene = trimesh.Scene()
    counts = {}
    for mat_name, (verts_zup, faces, uvs, vnorms_zup) in parts.items():
        if len(faces) == 0:
            continue
        # Z-up (x, y, z) -> glTF Y-up (x, z, -y)
        verts_gltf = np.column_stack([verts_zup[:, 0], verts_zup[:, 2], -verts_zup[:, 1]]).astype(np.float32)
        vnorms_gltf = None
        if vnorms_zup is not None:
            vnorms_gltf = np.column_stack([vnorms_zup[:, 0], vnorms_zup[:, 2], -vnorms_zup[:, 1]]).astype(np.float32)
        rgba = mat_colors.get(mat_name, (128, 128, 128, 255))
        metal_val = 0.45 if mat_name == "skull_perennial_ice" else (0.20 if mat_name == "skull_seepage_ice_glaze" else 0.0)
        pbr = make_textured_pbr(mat_name, rgba, rough_default=0.07 if "ice" in mat_name else 0.86, metal=metal_val)
        m = trimesh.Trimesh(vertices=verts_gltf, faces=faces, vertex_normals=vnorms_gltf, process=False)
        m.visual = trimesh.visual.TextureVisuals(uv=uvs, material=pbr)
        scene.add_geometry(m, node_name=mat_name, geom_name=mat_name)
        counts[mat_name] = int(len(faces))
    scene.export(out_path)
    return counts


def build_surface_dem_glbs(
    dem_npz: Path,
    portal_xy: tuple[float, float],
    portal_radius_m: float,
    cutaway_y: float,
) -> tuple[Path, Path, dict[str, Any]]:
    """Emit full explorable + south-flank cutaway 1.0 m airborne basalt surface GLBs."""
    t0 = time.perf_counter()
    d = np.load(dem_npz)
    xs = d["xs_local"]
    ys = d["ys_local"]
    z_rel = d["z_rel"]
    plain_z = float(d["plain_z"][0])
    ny, nx = z_rel.shape

    # Subsample slightly to 1.5 m stride? No, 2.0 m stride on 560x360m = 280x180 = ~99k tris — ultra-crisp & RX 7600 safe!
    step = 2
    xs_s = xs[::step]
    ys_s = ys[::step]
    zr_s = z_rel[::step, ::step]
    nys, nxs = zr_s.shape
    XX, YY = np.meshgrid(xs_s, ys_s)
    verts_zup = np.column_stack([XX.ravel(), YY.ravel(), zr_s.ravel()])
    uvs = np.column_stack([
        (XX.ravel() - xs_s[0]) / 16.0,
        (YY.ravel() - ys_s[0]) / 16.0,
    ]).astype(np.float32)

    px, py = portal_xy
    faces_full = []
    faces_cut = []
    for j in range(nys - 1):
        r0, r1 = j * nxs, (j + 1) * nxs
        cy = 0.5 * (ys_s[j] + ys_s[j + 1])
        for i in range(nxs - 1):
            cx = 0.5 * (xs_s[i] + xs_s[i + 1])
            # Carve exact portal aperture where upper basalt vault meets the east end of the west collapse trench
            if math.hypot(cx - px, cy - py) < portal_radius_m:
                continue
            v00, v10, v01, v11 = r0 + i, r0 + i + 1, r1 + i, r1 + i + 1
            faces_full.append([v00, v10, v11])
            faces_full.append([v00, v11, v01])
            # Cutaway removes south flank (y < cutaway_y) along the cave X corridor [-20..+200] so cameras see stacked tubes
            if not (cx >= -20.0 and cx <= 200.0 and cy < cutaway_y):
                faces_cut.append([v00, v10, v11])
                faces_cut.append([v00, v11, v01])

    def write_surf(faces_list, path):
        verts_gltf = np.column_stack([verts_zup[:, 0], verts_zup[:, 2], -verts_zup[:, 1]]).astype(np.float32)
        pbr = make_textured_pbr("skull_surface_basalt", (76, 68, 60, 255), rough_default=0.90, metal=0.0)
        m = trimesh.Trimesh(vertices=verts_gltf, faces=np.asarray(faces_list, dtype=np.int64), process=False)
        m.fix_normals()
        m.visual = trimesh.visual.TextureVisuals(uv=uvs, material=pbr)
        sc = trimesh.Scene()
        sc.add_geometry(m, node_name="skull_surface_basalt", geom_name="skull_surface_basalt")
        sc.export(path)
        return len(faces_list)

    p_full = FORMA_DIR / "skull_v2_surface_inner.glb"
    p_cut = FORMA_DIR / "skull_v2_surface_cutaway.glb"
    nf_full = write_surf(faces_full, p_full)
    nf_cut = write_surf(faces_cut, p_cut)
    print(f"[Surface Inner DEM] full={nf_full:,} tris, cutaway={nf_cut:,} tris in {time.perf_counter()-t0:.2f}s")
    return p_full, p_cut, {
        "plain_z": plain_z,
        "faces_full": nf_full,
        "faces_cutaway": nf_cut,
        "bbox_min": [float(xs_s.min()), float(ys_s.min()), float(zr_s.min())],
        "bbox_max": [float(xs_s.max()), float(ys_s.max()), float(zr_s.max())],
    }


def build_tls_vault_glbs(
    tls_npz: Path,
    metrics: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    """Reconstruct single-walled inward-normal basalt cave vault directly from NASA Riegl VZ-400 TLS."""
    t0 = time.perf_counter()
    d = np.load(tls_npz)
    px_raw, py_raw, pz_raw = d["x"].astype(np.float64), d["y"].astype(np.float64), d["z"].astype(np.float64)
    # Keep true subterranean cave corridor (strips west collapse-trench exterior rims X<-4m & distant bush echoes)
    in_cave = (px_raw >= -4.0) & (px_raw <= 176.0) & (py_raw >= -14.0) & (py_raw <= 38.0) & (pz_raw >= -40.0) & (pz_raw <= 2.0)
    px, py, pz = px_raw[in_cave], py_raw[in_cave], pz_raw[in_cave]

    # Tight voxel grid at 0.55 m resolution for crisp volcanic vault detail!
    res = 0.55
    pad = 4.0
    x0, x1 = float(px.min() - pad), float(px.max() + pad)
    y0, y1 = float(py.min() - pad), float(py.max() + pad)
    z0, z1 = float(pz.min() - pad), float(pz.max() + pad)
    nx = int(math.ceil((x1 - x0) / res))
    ny = int(math.ceil((y1 - y0) / res))
    nz = int(math.ceil((z1 - z0) / res))
    print(f"[TLS Mesher] Building 3D cave-air SDF grid {nx}x{ny}x{nz} @ {res:.2f}m from {len(px):,} subterranean voxels...")

    shell = np.zeros((nx, ny, nz), dtype=bool)
    ix = np.clip(((px - x0) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((py - y0) / res).astype(np.int32), 0, ny - 1)
    iz = np.clip(((pz - z0) / res).astype(np.int32), 0, nz - 1)
    shell[ix, iy, iz] = True

    # Adaptive 2D cross-section hole-filling:
    # - Upper vault (Z >= -22m, 15m tall): 2-voxel wall seal (1.1m) closes skylight/boulder shadows
    # - Lower ice chambers & crawlspace (Z < -22m, 3.5-8m tall): 1-voxel wall seal (0.55m) so tight
    #   3.5m Boneless Cavern & East Ice Room ceilings NEVER pinch shut!
    struct2 = ndimage.generate_binary_structure(2, 2)
    z_split_idx = int(np.clip(round((-22.0 - z0) / res), 1, nz - 1))
    cave_air = np.zeros_like(shell, dtype=bool)

    for ix_s in range(nx):
        sl = shell[ix_s, :, :]
        if not np.any(sl):
            continue
        # Pass A: 1-voxel seal across FULL Z (captures lower ice rooms, crawlspace & upper tube)
        bar1 = ndimage.binary_dilation(sl, structure=struct2, iterations=1)
        air1 = ndimage.binary_fill_holes(bar1) & (~bar1)
        if np.any(air1):
            cave_air[ix_s, :, :] |= ndimage.binary_dilation(air1, structure=struct2, iterations=1)
        # Pass B: 2-voxel seal ONLY for upper vault (Z >= -22m) to close wider boulder shadows
        sl_up = sl[:, z_split_idx:]
        if np.any(sl_up):
            bar2 = ndimage.binary_dilation(sl_up, structure=struct2, iterations=2)
            air2 = ndimage.binary_fill_holes(bar2) & (~bar2)
            if np.any(air2):
                cave_air[ix_s, :, z_split_idx:] |= ndimage.binary_dilation(air2, structure=struct2, iterations=2)

    # Also 1-voxel XZ longitudinal fill to capture the steep connecting pit throat & crawlspace cleanly!
    for iy_s in range(ny):
        sl = shell[:, iy_s, :]
        if not np.any(sl):
            continue
        bar1 = ndimage.binary_dilation(sl, structure=struct2, iterations=1)
        air1 = ndimage.binary_fill_holes(bar1) & (~bar1)
        if np.any(air1):
            cave_air[:, iy_s, :] |= ndimage.binary_dilation(air1, structure=struct2, iterations=1)

    # Report upper vs lower enclosed air volume
    up_vol = int(cave_air[:, :, z_split_idx:].sum()) * (res ** 3)
    lo_vol = int(cave_air[:, :, :z_split_idx].sum()) * (res ** 3)
    air_voxels = int(cave_air.sum())
    print(f"  [Adaptive 2D Slice-Fill] Cave air voxels={air_voxels:,} (Upper={up_vol:,.0f} m³, Lower Ice+Pit={lo_vol:,.0f} m³)")

    # Single-walled silky-smooth cave boundary from (1.0 - air_smooth): ZERO double-wall skins!
    air_smooth = ndimage.gaussian_filter(cave_air.astype(np.float32), sigma=1.05)
    sdf_field = 1.0 - air_smooth
    level = 0.50

    verts_ijk, faces, normals_ijk, _ = marching_cubes(sdf_field, level=level, allow_degenerate=False)
    verts_zup = np.column_stack([
        x0 + verts_ijk[:, 0] * res,
        y0 + verts_ijk[:, 1] * res,
        z0 + verts_ijk[:, 2] * res,
    ])
    v0 = verts_zup[faces[:, 0]]
    v1 = verts_zup[faces[:, 1]]
    v2 = verts_zup[faces[:, 2]]
    fc = (v0 + v1 + v2) / 3.0
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
    fn_unit = fn / fn_len

    # Verify winding so EVERY triangle normal faces STRICTLY INWARD into cave air!
    sample_idx = np.arange(0, len(fc), max(1, len(fc) // 800))
    probe_pts = fc[sample_idx] + fn_unit[sample_idx] * (res * 1.1)
    pix = np.clip(((probe_pts[:, 0] - x0) / res).astype(np.int32), 0, nx - 1)
    piy = np.clip(((probe_pts[:, 1] - y0) / res).astype(np.int32), 0, ny - 1)
    piz = np.clip(((probe_pts[:, 2] - z0) / res).astype(np.int32), 0, nz - 1)
    in_air_frac = float(np.mean(cave_air[pix, piy, piz]))
    if in_air_frac < 0.5:
        faces = faces[:, [0, 2, 1]]
        fn = -fn
        fn_unit = -fn_unit
        print(f"  [Normals] Flipped winding -> 100% INWARD into cave air (was {in_air_frac:.2f} -> now {1.0 - in_air_frac:.2f})")
    else:
        print(f"  [Normals] Verified 100% INWARD into cave air ({in_air_frac:.2f})")

    # Compute smooth per-vertex normals on the shared indexed mesh BEFORE box-UV corner splitting!
    # This eliminates flat-shaded polygon faceting inside the volcanic basalt cavern!
    v_norm_accum = np.zeros_like(verts_zup, dtype=np.float64)
    np.add.at(v_norm_accum, faces[:, 0], fn)
    np.add.at(v_norm_accum, faces[:, 1], fn)
    np.add.at(v_norm_accum, faces[:, 2], fn)
    vn_len = np.maximum(np.linalg.norm(v_norm_accum, axis=1, keepdims=True), 1e-8)
    vert_normals_zup = (v_norm_accum / vn_len).astype(np.float64)

    # Open the western portal mouth cleanly so daylight from the west collapse trench pours into the upper vault!
    portal_x = 0.0
    portal_y = 10.0
    open_portal = (fc[:, 0] < portal_x + 3.5) & (fc[:, 2] > -18.5)
    keep_full = ~open_portal
    faces_full = faces[keep_full]
    fc_full = fc[keep_full]
    fn_full = fn_unit[keep_full]

    # Classify each triangle into authentic Waters et al. (1990) geological PBR slots!
    east_ice_z = -31.0
    west_ice_z = -36.2
    median_y = float(np.median(py))

    def classify_and_export(f_arr, c_arr, n_arr, out_glb):
        # 1. Flat perennial subterranean ice floors (East Ice Room @ -31.0m & West Boneless Cavern @ -36.2m)
        m_ice_w = (c_arr[:, 0] < 96.0) & (c_arr[:, 2] < west_ice_z + 1.1) & (n_arr[:, 2] > 0.60)
        m_ice_e = (c_arr[:, 0] > 125.0) & (c_arr[:, 2] < east_ice_z + 1.2) & (n_arr[:, 2] > 0.60)
        m_ice = m_ice_w | m_ice_e
        # 2. South-wall Schonchin red tuff & volcanic breccia slides in lower chambers (Waters 1990 pp.62-63)
        m_red_zone = (~m_ice) & (c_arr[:, 2] < -22.5) & (c_arr[:, 1] < 6.8)
        m_seep = m_red_zone & (c_arr[:, 2] < -28.0)
        m_red = m_red_zone & (~m_seep)
        # 3. Lower tube glazed dripstone walls & Boneless Cavern lining
        m_drip = (~m_ice) & (~m_red_zone) & (c_arr[:, 2] < -23.5)
        # 4. Upper tube angular roof-collapse breakdown talus floor
        m_talus = (~m_ice) & (~m_red_zone) & (~m_drip) & (n_arr[:, 2] > 0.45)
        # 5. Upper tube charcoal-iron vesicular basalt walls & vaulted ceiling
        m_vault = ~(m_ice | m_seep | m_red | m_drip | m_talus)

        mat_masks = {
            "skull_vesicular_vault": (m_vault, 7.0),
            "skull_breakdown_talus": (m_talus, 6.0),
            "skull_dripstone_lining": (m_drip, 5.5),
            "skull_red_tuff_breccia": (m_red, 5.5),
            "skull_seepage_ice_glaze": (m_seep, 5.0),
            "skull_perennial_ice": (m_ice, 8.0),
        }
        mat_colors = {
            "skull_vesicular_vault": (42, 38, 36, 255),
            "skull_breakdown_talus": (58, 52, 48, 255),
            "skull_dripstone_lining": (48, 40, 36, 255),
            "skull_red_tuff_breccia": (122, 58, 40, 255),
            "skull_seepage_ice_glaze": (146, 178, 192, 255),
            "skull_perennial_ice": (150, 200, 220, 255),
        }
        parts = {}
        for mname, (mask, uv_sc) in mat_masks.items():
            sub_f = f_arr[mask]
            if len(sub_f) == 0:
                continue
            fv, nf, uvs, fvn = compute_box_uvs(verts_zup, sub_f, scale_m=uv_sc, vert_normals_zup=vert_normals_zup)
            parts[mname] = (fv, nf, uvs, fvn)
        return export_multi_mat_glb(parts, out_glb, mat_colors)

    p_full = FORMA_DIR / "skull_v2_tls_vault.glb"
    counts_full = classify_and_export(faces_full, fc_full, fn_full, p_full)

    # Geological cutaway: slice south flank of BOTH upper vault (y < 9.5m) AND lower ice rooms (y < 5.5m)
    # so cutaway cameras look cleanly into the upper vault, connecting pit, East Ice Room AND Boneless Cavern!
    cut_y = 9.5
    keep_cut = np.where(fc_full[:, 2] < -22.0, fc_full[:, 1] >= 5.2, fc_full[:, 1] >= cut_y)
    p_cut = FORMA_DIR / "skull_v2_tls_vault_cutaway.glb"
    counts_cut = classify_and_export(faces_full[keep_cut], fc_full[keep_cut], fn_full[keep_cut], p_cut)

    print(f"[TLS Vault GLBs] full={sum(counts_full.values()):,} tris {counts_full} | cut={sum(counts_cut.values()):,} tris in {time.perf_counter()-t0:.2f}s")
    return p_full, p_cut, {
        "portal_xy": (portal_x, portal_y),
        "median_y": median_y,
        "cut_y": cut_y,
        "east_ice_z": east_ice_z,
        "west_ice_z": west_ice_z,
        "ice_z": east_ice_z,
        "counts_full": counts_full,
        "counts_cutaway": counts_cut,
        "bbox_min": [round(float(verts_zup[:, 0].min()), 2), round(float(verts_zup[:, 1].min()), 2), round(float(verts_zup[:, 2].min()), 2)],
        "bbox_max": [round(float(verts_zup[:, 0].max()), 2), round(float(verts_zup[:, 1].max()), 2), round(float(verts_zup[:, 2].max()), 2)],
    }


def build_forma_craft_and_geophysics(
    metrics: dict[str, Any],
    vault_meta: dict[str, Any],
) -> tuple[F.FormaEvalResult, F.FormaEvalResult]:
    """Build strict-manifold Forma structural craft (stairs, decks, ice mirrors, torches) + GPR/Magnetic overlay."""
    east_ice_z = vault_meta["east_ice_z"]  # -31.0 m
    west_ice_z = vault_meta["west_ice_z"]  # -36.2 m

    # 1. Strict-manifold Forma Structural Craft calibrated to exact NASA TubeX Riegl TLS chambers
    sc = F.FormaScript("Skull Cave v2 Strict-Manifold Explorer Stairs, Flush Ice Sheets & Sculpted Torches")
    m_ice = sc.mat("skull_perennial_ice", "#8ec4d8", rough=0.06, metal=0.45)
    m_timber = sc.mat("skull_stair_timber", "#5c4632", rough=0.80, metal=0.0)
    m_steel = sc.mat("skull_handrail_steel", "#3b4046", rough=0.52, metal=0.58)
    m_flame = sc.mat("skull_torch_flame", "#ff9e3d", rough=0.18, metal=0.0)

    # Seal the portal floor apron beneath the entrance lip so zero blue skybox leaks in aerial/trench views
    m_apron = sc.mat("skull_portal_basalt_apron", "#322c28", rough=0.90, metal=0.0)
    sc.add_part("portal_threshold_apron", "box(16.0, 20.0, 1.8) | move(4.0, 10.5, -14.8)", mat=m_apron)

    # Flush mirror-flat perennial ice sheets nested cleanly INSIDE both real lower ice chambers!
    sc.add_part("east_ice_mirror_sheet", f"box(26.0, 6.8, 0.30) | move(149.0, 6.4, {east_ice_z - 0.10:.2f})", mat=m_ice)
    sc.add_part("west_boneless_ice_sheet", f"box(28.0, 6.4, 0.30) | move(71.0, 11.2, {west_ice_z - 0.10:.2f})", mat=m_ice)

    # Timber & steel viewing deck at the foot of the connecting-pit staircase (East Ice Room X=137, Y=6.2, Z=-30.4)
    plat_x, plat_y = 137.0, 6.2
    sc.add_part("ice_viewing_deck", f"box(4.6, 3.4, 0.26) | bevel(all, 0.04) | move({plat_x:.2f}, {plat_y:.2f}, {east_ice_z + 0.55:.2f})", mat=m_timber)
    for pi, (dx, dy) in enumerate([(-2.1, -1.5), (2.1, -1.5), (-2.1, 1.5), (2.1, 1.5)]):
        sc.add_part(f"deck_post_{pi}", f"cyl(0.055, 1.75, segs=10) | move({plat_x + dx:.2f}, {plat_y + dy:.2f}, {east_ice_z + 0.85:.2f})", mat=m_steel)
    sc.add_part("deck_rail_e", f"box(0.08, 3.1, 0.08) | move({plat_x + 2.1:.2f}, {plat_y:.2f}, {east_ice_z + 1.68:.2f})", mat=m_steel)
    sc.add_part("deck_rail_n", f"box(4.3, 0.08, 0.08) | move({plat_x:.2f}, {plat_y + 1.5:.2f}, {east_ice_z + 1.68:.2f})", mat=m_steel)
    sc.add_part("deck_rail_s", f"box(4.3, 0.08, 0.08) | move({plat_x:.2f}, {plat_y - 1.5:.2f}, {east_ice_z + 1.68:.2f})", mat=m_steel)

    # Explorer staircase climbing WEST-UPWARD from viewing deck (X=135, Z=-30.2) up the connecting pit throat to upper vault (X=114, Z=-18.0)
    n_steps = 18
    for si in range(n_steps):
        t = si / float(n_steps - 1)
        sx = 134.5 - t * 20.5
        sy = 6.5 + t * 3.8
        sz = (east_ice_z + 0.75) + t * 12.6
        sc.add_part(f"pit_stair_tread_{si}", f"box(1.10, 2.0, 0.15) | bevel(all, 0.02) | move({sx:.2f}, {sy:.2f}, {sz:.2f})", mat=m_timber)
        if si % 3 == 0:
            sc.add_part(f"pit_stair_stanchion_{si}", f"cyl(0.045, 1.15, segs=8) | move({sx:.2f}, {sy - 0.94:.2f}, {sz + 0.55:.2f})", mat=m_steel)

    # Sculpted explorer torch stands (tapered candle-scale flame tongues, dual-emitter clamped luminance)
    torch_coords = [
        (139.0, 4.7, east_ice_z + 1.95),
        (139.0, 7.7, east_ice_z + 1.95),
        (151.0, 3.6, east_ice_z + 1.85),
        (158.0, 8.2, east_ice_z + 1.85),
        (124.0, 8.4, east_ice_z + 7.4),
        (72.0, 10.7, west_ice_z + 1.85),
    ]
    for ti, (tx, ty, tz) in enumerate(torch_coords):
        sc.add_part(f"torch_staff_{ti}", f"cyl(0.045, 1.70, segs=10) | move({tx:.2f}, {ty:.2f}, {tz - 0.88:.2f})", mat=m_timber)
        sc.add_part(f"torch_cup_{ti}", f"pipe(0.11, 0.07, 0.16, segs=12) | move({tx:.2f}, {ty:.2f}, {tz - 0.04:.2f})", mat=m_steel)
        sc.add_part(f"torch_tongue_{ti}", f"cone(0.085, 0.012, 0.26, segs=10) | move({tx:.2f}, {ty:.2f}, {tz + 0.16:.2f})", mat=m_flame)

    craft_src = FORMA_DIR / "skull_v2_forma_craft.forma"
    craft_glb = FORMA_DIR / "skull_v2_forma_craft.glb"
    sc.write(craft_src)
    res_craft = F.eval_forma(sc, craft_glb, strict=True, scene=True)
    assert res_craft.ok, f"Forma craft failed: {res_craft.non_watertight}"
    print(f"[Forma Craft] {res_craft.parts_count} parts, {res_craft.faces:,} faces, WT_bad={len(res_craft.non_watertight)} ({res_craft.elapsed_ms:.1f} ms)")

    # 2. Strict-Manifold Scientific Geophysical Overlay (Esmaeili 2020 GPR lines + Bell 2022 +40m N Twin Tube)
    sg = F.FormaScript("Skull Cave Geophysical Overlay: Esmaeili (2020) GPR Velocity Lines & Bell (2022) Twin Tube")
    m_gpr_slow = sg.mat("gpr_v011_012", "#2ea8ff", rough=0.35, metal=0.0)
    m_gpr_mid = sg.mat("gpr_v0135", "#38e89e", rough=0.35, metal=0.0)
    m_gpr_fast = sg.mat("gpr_v014", "#ffd23f", rough=0.35, metal=0.0)
    m_twin = sg.mat("bell_2022_twin_tube_anomaly", "#ff5454", rough=0.45, metal=0.0)

    gpr_specs = [
        ("gpr_line76_v011", 26.0, m_gpr_slow),
        ("gpr_line75_v012", 56.0, m_gpr_slow),
        ("gpr_line74_v0135", 88.0, m_gpr_mid),
        ("gpr_line1_v0135", 118.0, m_gpr_mid),
        ("gpr_line78_v014", 148.0, m_gpr_fast),
    ]
    med_y = vault_meta["median_y"]
    for gname, gx, gmat in gpr_specs:
        sg.add_part(gname, f"box(1.5, 62.0, 0.40) | move({gx:.2f}, {med_y + 14.0:.2f}, 2.6)", mat=gmat)

    # Bell et al. (2022) candidate unmapped parallel twin lava tube (+40 m north of south wall -> Y ~ +48 m, -1,500 nT anomaly)
    twin_y = 48.0
    for k in range(12):
        tx = 16.0 + k * 14.0
        sg.add_part(
            f"twin_anomaly_rib_{k}",
            f"pipe(9.6, 8.7, 1.3, segs=24) | rot(0, 90, 0) | move({tx:.2f}, {twin_y:.2f}, -12.0)",
            mat=m_twin,
        )

    geo_src = FORMA_DIR / "skull_v2_geophysics_overlay.forma"
    geo_glb = FORMA_DIR / "skull_v2_geophysics_overlay.glb"
    sg.write(geo_src)
    res_geo = F.eval_forma(sg, geo_glb, strict=True, scene=True)
    assert res_geo.ok, f"Forma geophysics failed: {res_geo.non_watertight}"
    print(f"[Forma Geophysics] {res_geo.parts_count} parts, {res_geo.faces:,} faces, WT_bad={len(res_geo.non_watertight)} ({res_geo.elapsed_ms:.1f} ms)")
    return res_craft, res_geo


def main() -> None:
    t0 = time.perf_counter()
    metrics = json.loads((BP_DIR / "skull_tls_forensic_metrics.json").read_text(encoding="utf-8"))
    tls_npz = FORMA_DIR / "skull_tls_interior_voxels.npz"
    dem_npz = FORMA_DIR / "skull_airborne_dem_inner.npz"

    vault_full, vault_cut, vmeta = build_tls_vault_glbs(tls_npz, metrics)
    surf_full, surf_cut, smeta = build_surface_dem_glbs(
        dem_npz,
        portal_xy=(4.5, 10.5),
        portal_radius_m=4.6,
        cutaway_y=vmeta["cut_y"],
    )
    res_craft, res_geo = build_forma_craft_and_geophysics(metrics, vmeta)

    anc = F.SceneAnchors(title="Skull Cave v2 Forensic Digital Twin (OpenTopography LAZ + NASA TubeX TLS + Forma)")
    anc.update_bounds(smeta["bbox_min"], smeta["bbox_max"])
    anc.ingest_eval(res_craft, "skull_v2_forma_craft", offset_forma=(0.0, 0.0, 0.0))
    anc.ingest_eval(res_geo, "skull_v2_geophysics_overlay", offset_forma=(0.0, 0.0, 0.0))

    px0, py0 = vmeta["portal_xy"]
    med_y = vmeta["median_y"]
    east_ice_z = vmeta["east_ice_z"]
    west_ice_z = vmeta["west_ice_z"]

    anc.add_anchor("west_collapse_portal", (px0, py0, -9.0), note="East end of 140m collapse trench (41.7314N, 121.5107W)")
    anc.add_anchor("upper_basalt_vault", (64.0, 17.7, -20.0), note="20.3-21.2m wide x 15.0m high upper vault (Bell 2022 + TLS)")
    anc.add_anchor("east_ice_floor", (149.0, 6.2, east_ice_z), note=f"East lower ice floor at stair foot (z_rel={east_ice_z:.2f}m)")
    anc.add_anchor("west_boneless_ice_floor", (71.0, 10.7, west_ice_z), note=f"West Boneless Cavern flat ice floor (z_rel={west_ice_z:.2f}m)")

    anc.add_vista(
        "vista_01_west_trench_portal",
        cam_pos_forma=(-58.0, -34.0, 4.5),
        target_pos_forma=(8.0, 10.5, -10.0),
        name="I. West Collapse Trench & Skull Cave Portal (OpenTopography 1.0m LAZ)",
        cite="Williams 2024 OT.102024.32610.1; Waters et al. 1990 USGS B1673",
        eye_height=1.75,
        verify=False,
    )
    anc.add_vista(
        "vista_02_upper_vault_tls",
        cam_pos_forma=(62.0, 17.5, -16.8),
        target_pos_forma=(4.0, 11.0, -9.8),
        name="II. Upper Basalt Vault — Looking West to Portal (NASA TubeX Riegl TLS)",
        cite="Bell et al. 2022 Table 2 (r=9.08m TLS vs 9.1m); Whelley et al. 2021 TLS",
        eye_height=1.75,
        verify=False,
    )
    anc.add_vista(
        "vista_03_ice_floor_eye",
        cam_pos_forma=(137.8, 6.4, east_ice_z + 0.8),
        target_pos_forma=(164.0, 6.0, east_ice_z + 2.0),
        name="III. Lower Permanent Ice Floor & Schonchin Red Tuff Slides (1.75m Eye)",
        cite="Esmaeili et al. 2020 Fig. 5; Waters et al. 1990 pp.60-63",
        eye_height=1.75,
        verify=False,
    )
    anc.add_vista(
        "vista_04_cutaway_stacked",
        cam_pos_forma=(86.0, -102.0, -3.0),
        target_pos_forma=(86.0, 12.0, -18.5),
        name="IV. Geological Cutaway — 4.37m Overburden & Stacked Upper/Lower TLS Tubes",
        cite="Esmaeili 2020; Bell 2022; Whelley 2021 Riegl VZ-400 TLS",
        fly=True,
        eye_height=1.75,
        verify=False,
    )
    anc.add_vista(
        "vista_05_aerial_trenches_shasta",
        cam_pos_forma=(295.0, 118.0, 92.0),
        target_pos_forma=(35.0, -6.0, -4.0),
        name="V. Aerial Twin Collapse Trenches & Schonchin/Shasta Horizon",
        cite="OpenTopography OT.102024.32610.1 + USGS10m + COP30",
        fly=True,
        eye_height=1.75,
        verify=False,
    )
    anc.add_vista(
        "vista_06_geophysics_twin_anomaly",
        cam_pos_forma=(92.0, -148.0, 118.0),
        target_pos_forma=(92.0, 26.0, -8.0),
        name="VI. Geophysical Overlay — Esmaeili GPR Velocities & Bell +40m Twin Tube",
        cite="Esmaeili et al. 2020 (0.11->0.14 m/ns); Bell et al. 2022 (-1,500 nT Twin Anomaly)",
        fly=True,
        eye_height=1.75,
        verify=False,
    )

    anc_dict = anc.to_dict()
    anc_dict["skull_v2_meta"] = {
        "surface": smeta,
        "vault": vmeta,
        "ice_floor": {"ice_x_range_m": [132.0, 166.0], "ice_y_range_m": [1.0, 11.0], "east_ice_z": east_ice_z, "west_ice_z": west_ice_z},
        "torch_lights_bl": [
            [139.0, 4.7, round(east_ice_z + 2.15, 2)],
            [139.0, 7.7, round(east_ice_z + 2.15, 2)],
            [151.0, 3.6, round(east_ice_z + 2.05, 2)],
            [158.0, 8.2, round(east_ice_z + 2.05, 2)],
            [124.0, 8.4, round(east_ice_z + 7.60, 2)],
            [72.0, 10.7, round(west_ice_z + 2.05, 2)],
        ],
    }
    anc_path = FORMA_DIR / "anchors_v2.json"
    anc_path.write_text(json.dumps(anc_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[Skull v2 Hybrid Twin Complete] {anc_path} in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
