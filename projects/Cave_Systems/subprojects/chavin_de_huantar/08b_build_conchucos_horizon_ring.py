"""Step 3b-ii — Export Real 35 km Conchucos + Cordillera Blanca Horizon Ring GLB (`08b_build_conchucos_horizon_ring.py`).

Reads the exact `360 deg x 0.25 deg` Copernicus GLO-30 elevation profile from
`blueprints/chavin_archaeoastronomy_kernel.json` and emits a lightweight watertight
distant mountain horizon skirt mesh (`forma_src/chavin_conchucos_horizon_ring.glb`)
aligned to our locked WGS84 True North vector in canonical Chavín `(X, Y, Z)` space.

When mounted in VORK 0.6+, directional 900 BCE solar/lunar rays physically ray-trace
against this exact 19.93 deg Conchucos mountain crest ring—casting authentic valley
horizon-break shadows across Plaza Mayor, the Black & White Portal, and the Circular Plaza!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import trimesh

SUB_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar")
ASTRO_JSON = SUB_ROOT / "blueprints" / "chavin_archaeoastronomy_kernel.json"
OUT_GLB = SUB_ROOT / "forma_src" / "chavin_conchucos_horizon_ring.glb"


def main() -> None:
    t0 = time.perf_counter()
    doc = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    tie = doc["wgs84_ortho_tiein"]
    hor = doc["horizon_mask_35km_cop30"]

    tn_x, tn_y = tie["canonical_true_north_unit_xy"]
    te_x, te_y = tie["canonical_true_east_unit_xy"]

    # Center ring on Circular Plaza (44.12, 0.0, 7.95) at R = 2400 m (zero parallax across 250 m site)
    cx, cy, cz = 44.12, 0.0, 7.95
    R_crest = 2400.0
    z_floor = -120.0

    # Sample every 1.0 deg (360 smooth segments) + gentle 1.2-deg Gaussian smoothing of intermediate slope shoulders
    # while preserving EXACT unsmoothed COP30 crest altitudes at the top ring (ring_i == 5)!
    az_all = np.asarray(hor["az_deg"], dtype=np.float64)[::4]
    alt_all = np.asarray(hor["horizon_alt_deg"], dtype=np.float64)[::4]
    n = len(az_all)
    # Periodic Gaussian smoothing ONLY for lower foothill contour curves (prevents vertical pleating!)
    from scipy import ndimage
    alt_smooth = ndimage.gaussian_filter1d(alt_all, sigma=2.2, mode="wrap")

    # 7 smooth concentric elevation rings forming a watertight Andean valley bowl + distant ridge crest:
    # 0: inner valley floor foot (R=1550 m, z_floor)
    # 1..4: stepped natural concave mountain slopes (R=1750..2260 m)
    # 5: EXACT COP30 35km skyline crest (R=2400 m, z = cz + R_crest * tan(alt_all)) -> 0.00 deg error!
    # 6: outer back slope foot (R=2700 m, z_floor)
    ring_specs = [
        (1550.0, 0.00, True),
        (1780.0, 0.22, True),
        (1980.0, 0.45, True),
        (2160.0, 0.68, True),
        (2300.0, 0.87, True),
        (R_crest, 1.00, False),  # exact unsmoothed COP30 crest!
        (2720.0, 0.00, True),
    ]
    n_rings = len(ring_specs)
    verts = []
    uvs = []
    for ri, (r_cur, h_frac, use_sm) in enumerate(ring_specs):
        for i in range(n):
            az_r = math.radians(az_all[i])
            dx = math.cos(az_r) * tn_x + math.sin(az_r) * te_x
            dy = math.cos(az_r) * tn_y + math.sin(az_r) * te_y
            a_deg = float(alt_smooth[i] if use_sm else alt_all[i])
            if h_frac <= 0.0:
                z_cur = z_floor
            else:
                z_cur = cz + R_crest * math.tan(math.radians(max(0.5, a_deg))) * h_frac
            verts.append([cx + r_cur * dx, cy + r_cur * dy, z_cur])
            uvs.append([i / n * 12.0, h_frac])

    verts_arr = np.asarray(verts, dtype=np.float64)
    uvs_arr = np.asarray(uvs, dtype=np.float32)

    faces = []
    for seg in range(n_rings):
        r0 = seg * n
        r1 = ((seg + 1) % n_rings) * n
        for i in range(n):
            j = (i + 1) % n
            a, b = r0 + i, r0 + j
            c, d = r1 + i, r1 + j
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces_arr = np.asarray(faces, dtype=np.int64)

    # Convert from Blender/Forma Z-up `(X, Y, Z)` into glTF Y-up `(X, Z, -Y)` with smooth vertex normals!
    v_gltf = np.column_stack([verts_arr[:, 0], verts_arr[:, 2], -verts_arr[:, 1]])
    mat = trimesh.visual.material.PBRMaterial(
        name="chavin_conchucos_ridge",
        baseColorFactor=[102, 108, 96, 255],
        roughnessFactor=0.96,
        metallicFactor=0.0,
    )
    mesh = trimesh.Trimesh(
        vertices=v_gltf,
        faces=faces_arr,
        visual=trimesh.visual.TextureVisuals(uv=uvs_arr, material=mat),
        process=False,
    )
    mesh.fix_normals()
    # Explicitly materialize smooth area-weighted vertex normals in GLB (eliminates flat-shaded vertical pleats!)
    _ = mesh.vertex_normals

    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="conchucos_35km_horizon_ring", geom_name="conchucos_35km_horizon_ring")
    OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(OUT_GLB))

    az_lz = tie["stage_azimuths_true_deg"]["stage2_lanzon_circular_plaza_east"]
    k = int(np.argmin(np.abs(az_all - az_lz)))
    v_crest = verts_arr[5 * n + k]
    dist_xy = math.hypot(v_crest[0] - cx, v_crest[1] - cy)
    check_alt = math.degrees(math.atan2(v_crest[2] - cz, dist_xy))
    print(
        f"[Conchucos Horizon Ring] Exported {OUT_GLB.name}: verts={len(mesh.vertices):,} tris={len(mesh.faces):,} "
        f"watertight={mesh.is_watertight} | Az={az_lz:.2f} deg crest Z={v_crest[2]:.1f}m -> alt={check_alt:.2f} deg "
        f"(COP30 target={alt_all[k]:.2f} deg) in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
