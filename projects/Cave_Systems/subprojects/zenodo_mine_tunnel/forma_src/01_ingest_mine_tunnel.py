"""Subproject 2 (Zenodo Mine Tunnel Benchmark, DOI 10.5281/zenodo.18835599):
Selective-Extraction Chunked Proxy Builder + SceneAnchors Generator.

Demonstrates zero-bloat archive handling: never unpacks the 2.2 GB OctreeDepth-12 STL
or 604 MB PLY from the 615.58 MB archive. Instead, selectively extracts only the
pre-decimated multi-LOD STL (`Cave_Segment1_simplified[30-10].stl`, 1.97 MB, ~39k tris)
and readmes, normalizes origin to floor Z=0, computes the tunnel principal axis and
walkable interior centerline points, exports a centered GLB + Forma support-rib proxy,
and emits `anchors.json` with sightline-verified interior + portal vistas.

Run with: projects/Cave_Systems/.venv/bin/python ...
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import trimesh

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as F

CAVE_ROOT = STUDIO_ROOT / "projects" / "Cave_Systems"
ZIP_PATH = CAVE_ROOT / "raw_scans" / "benchmarks" / "zenodo_18835599" / "dataset_UWB_Measurements_3D_Model_Mine_Tunnel.zip"
SUB_ROOT = CAVE_ROOT / "subprojects" / "zenodo_mine_tunnel"
EXTRACT_DIR = SUB_ROOT / "forma_src" / "extracted"
OUT_DIR = SUB_ROOT / "forma_src"

TARGET_STL_MEMBER = (
    "dataset_UWB_Measurements_3D_Model_Mine_Tunnel/"
    "Environment_Data/PolygonMesh/Quadric_Edge_Collapse_Decimation/"
    "Cave_Segment1_simplified[30-10].stl"
)
README_MEMBERS = [
    "dataset_UWB_Measurements_3D_Model_Mine_Tunnel/README.md",
    "dataset_UWB_Measurements_3D_Model_Mine_Tunnel/Environment_Data/PolygonMesh/Quadric_Edge_Collapse_Decimation/readme.txt",
]


def selective_extract() -> Path:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    stl_out = EXTRACT_DIR / Path(TARGET_STL_MEMBER).name
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for member in [TARGET_STL_MEMBER, *README_MEMBERS]:
            if member not in zf.namelist():
                continue
            dest = EXTRACT_DIR / Path(member).name
            if not dest.exists():
                dest.write_bytes(zf.read(member))
                print(f"[Selective Extract] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return stl_out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stl_path = selective_extract()

    mesh = trimesh.load_mesh(stl_path, force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    raw_bmin, raw_bmax = mesh.bounds
    raw_ext = raw_bmax - raw_bmin
    print(f"[Raw STL] verts={len(mesh.vertices):,} faces={len(mesh.faces):,} ext={np.round(raw_ext, 2)} bounds=({np.round(raw_bmin,2)} -> {np.round(raw_bmax,2)})")

    # Normalize: center XY at origin, set lowest floor percentile (p1) to Z = 0.0
    verts = mesh.vertices.copy()
    cx = float(0.5 * (raw_bmin[0] + raw_bmax[0]))
    cy = float(0.5 * (raw_bmin[1] + raw_bmax[1]))
    z_floor = float(np.percentile(verts[:, 2], 1.5))
    verts[:, 0] -= cx
    verts[:, 1] -= cy
    verts[:, 2] -= z_floor

    # Align principal horizontal tunnel axis with +X via 2D PCA so cameras & Forma ribs align cleanly
    xy = verts[:, :2]
    cov = np.cov(xy.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    ang = float(np.arctan2(principal[1], principal[0]))
    c, s = np.cos(-ang), np.sin(-ang)
    R2 = np.array([[c, -s], [s, c]])
    verts[:, :2] = xy @ R2.T
    mesh.vertices = verts
    mesh.fix_normals()

    bmin, bmax = mesh.bounds
    ext = bmax - bmin
    print(f"[Aligned Tunnel] ext={np.round(ext, 2)} | X:[{bmin[0]:.2f},{bmax[0]:.2f}] Y:[{bmin[1]:.2f},{bmax[1]:.2f}] Z:[{bmin[2]:.2f},{bmax[2]:.2f}]")

    # Compute local centerline cross-sections along X to place interior cameras & Forma timber/steel props safely inside the bore
    xs = np.linspace(bmin[0] + 0.12 * ext[0], bmax[0] - 0.12 * ext[0], 7)
    centerline: list[list[float]] = []
    for xq in xs:
        slab = verts[np.abs(verts[:, 0] - xq) <= max(1.0, ext[0] * 0.04)]
        if len(slab) < 20:
            continue
        ym = float(np.median(slab[:, 1]))
        z_lo = float(np.percentile(slab[:, 2], 5))
        z_hi = float(np.percentile(slab[:, 2], 95))
        centerline.append([round(float(xq), 3), round(ym, 3), round(z_lo, 3), round(z_hi, 3)])

    # Export aligned real-scan mesh as GLB (Y-up glTF handled automatically by trimesh? Wait:
    # trimesh exports raw vertex coords to glTF; rotate Z-up -> Y-up so Blender/VORK glTF loaders read Z-up cleanly!)
    gltf_mesh = mesh.copy()
    # glTF 2.0 spec is Y-up (+X right, +Y up, -Z forward): map Z-up (x, y, z) -> glTF (x, z, -y)
    v_gltf = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]])
    gltf_mesh.vertices = v_gltf
    gltf_mesh.visual = trimesh.visual.ColorVisuals(mesh=gltf_mesh, face_colors=[115, 108, 100, 255])
    glb_out = OUT_DIR / "mine_tunnel_lod_scan.glb"
    gltf_mesh.export(glb_out)
    print(f"[Exported Aligned Scan GLB] {glb_out} ({glb_out.stat().st_size / 1e6:.2f} MB)")

    # Build strict-manifold Forma timber/steel survey beacons & rail track along centerline (millisecond CSG!)
    sc = F.FormaScript("Zenodo Mine Tunnel — Forma Survey Beacons & Floor Rail Props (Z-up meters)")
    m_rail = sc.mat("mine_steel_rail", "#484e54", rough=0.42, metal=0.58)
    m_timber = sc.mat("mine_oak_tie", "#5c432c", rough=0.86, metal=0.0)
    m_lamp = sc.mat("mine_survey_beacon", "#ffaa44", rough=0.18, metal=0.0)

    if len(centerline) >= 2:
        x0, x1 = centerline[0][0], centerline[-1][0]
        y_mid = float(np.mean([p[1] for p in centerline]))
        z_base = float(np.median([p[2] for p in centerline]))
        span = max(2.0, x1 - x0)
        xc = 0.5 * (x0 + x1)
        # Dual narrow-gauge mine rails + cross ties
        for side, dy in (("l", -0.35), ("r", 0.35)):
            sc.add_part(f"mine_rail_{side}", f"box({span:.2f}, 0.08, 0.10) | move({xc:.2f}, {y_mid + dy:.2f}, {z_base + 0.08:.2f})", mat=m_rail)
        n_ties = max(4, min(28, int(span / 1.2)))
        for ti in range(n_ties):
            tx = x0 + (ti + 0.5) * (span / n_ties)
            sc.add_part(f"mine_tie_{ti}", f"box(0.18, 1.10, 0.07) | move({tx:.2f}, {y_mid:.2f}, {z_base + 0.035:.2f})", mat=m_timber)
        # UWB / lighting survey tripods at centerline nodes (offset to side wall)
        for bi, pt in enumerate(centerline[::2]):
            sc.add_part(f"uwb_post_{bi}", f"cyl(0.06, 1.60, segs=10) | move({pt[0]:.2f}, {pt[1] + 0.95:.2f}, {pt[2] + 0.80:.2f})", mat=m_rail)
            sc.add_part(f"uwb_lamp_{bi}", f"sphere(0.14, segs=10) | move({pt[0]:.2f}, {pt[1] + 0.95:.2f}, {pt[2] + 1.66:.2f})", mat=m_lamp)

    props_glb = OUT_DIR / "mine_tunnel_forma_props.glb"
    sc.write(OUT_DIR / "mine_tunnel_forma_props.forma")
    pres = F.eval_forma(sc, props_glb, strict=True, scene=True)
    print(f"[Forma Props] parts={pres.parts_count} faces={pres.faces} WT_bad={len(pres.non_watertight)} ({pres.elapsed_ms:.1f} ms)")
    assert pres.ok

    # Emit SceneAnchors (`anchors.json`)
    anc = F.SceneAnchors(title="Zenodo 18835599 Subterranean Mine Tunnel Benchmark (Subproject 2)")
    anc.update_bounds(bmin.tolist(), bmax.tolist())
    anc.modules["mine_tunnel_lod_scan"] = {
        "glb": str(glb_out),
        "parts": 1,
        "faces": int(len(mesh.faces)),
        "offset_forma": [0.0, 0.0, 0.0],
        "offset_godot": [0.0, 0.0, 0.0],
        "bbox_min_forma": [round(float(v), 4) for v in bmin],
        "bbox_max_forma": [round(float(v), 4) for v in bmax],
    }
    anc.ingest_eval(pres, "mine_tunnel_forma_props", offset_forma=(0.0, 0.0, 0.0))

    p_start = centerline[0] if centerline else [float(bmin[0] + 2.0), 0.0, 0.0, 3.0]
    p_mid = centerline[len(centerline) // 2] if centerline else [0.0, 0.0, 0.0, 3.0]
    p_end = centerline[-1] if centerline else [float(bmax[0] - 2.0), 0.0, 0.0, 3.0]
    eye_h = min(1.75, max(1.1, 0.52 * (p_start[3] - p_start[2])))

    anc.add_anchor("tunnel_portal_a", (p_start[0], p_start[1], p_start[2] + eye_h))
    anc.add_anchor("tunnel_midpoint", (p_mid[0], p_mid[1], p_mid[2] + eye_h))
    anc.add_anchor("tunnel_portal_b", (p_end[0], p_end[1], p_end[2] + eye_h))
    anc.add_vista(
        "vista_interior_bore",
        cam_pos_forma=(p_start[0], p_start[1], p_start[2]),
        target_pos_forma=(p_end[0], p_end[1], p_end[2] + eye_h),
        name="Interior Tunnel Bore Sightline (Real LiDAR STL + Forma Rails)",
        cite="Zenodo 18835599 (CC-BY-4.0) Cave_Segment1_simplified[30-10].stl",
        eye_height=eye_h,
        verify=True,
    )
    anc.add_vista(
        "vista_exterior_cutaway",
        cam_pos_forma=(p_mid[0] - ext[0] * 0.45, -max(14.0, ext[0] * 0.75), max(10.0, ext[2] * 2.2)),
        target_pos_forma=(p_mid[0], p_mid[1], p_mid[2] + 0.5 * (p_mid[3] - p_mid[2])),
        name="Exterior 3D Tunnel Shell Overview",
        cite="Zenodo 18835599 (CC-BY-4.0)",
        fly=True,
        eye_height=1.75,
        verify=True,
    )
    anc_dict = anc.to_dict()
    anc_dict["centerline_stations"] = centerline
    anc_dict["source_archive_bytes"] = ZIP_PATH.stat().st_size
    anc_dict["extracted_stl_bytes"] = stl_path.stat().st_size
    anc_path = OUT_DIR / "anchors.json"
    anc_path.write_text(json.dumps(anc_dict, indent=2) + "\n", encoding="utf-8")

    bp = {
        "subproject": "zenodo_mine_tunnel",
        "title": "Subterranean Mine Tunnel Digital-Twin Benchmark (Zenodo 18835599)",
        "license": "CC-BY-4.0 (100% Commercial-Clean)",
        "source_doi": "10.5281/zenodo.18835599",
        "archive_size_mb": round(ZIP_PATH.stat().st_size / 1e6, 2),
        "selective_extract_mb": round(stl_path.stat().st_size / 1e6, 2),
        "faces": int(len(mesh.faces)),
        "extents_m": [round(float(v), 2) for v in ext],
        "centerline_stations": centerline,
    }
    (SUB_ROOT / "blueprints" / "mine_tunnel_blueprint.json").write_text(json.dumps(bp, indent=2) + "\n", encoding="utf-8")
    print(f"[Mine Tunnel Done] {anc_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
