"""Step 3 (Chavín VGM Rebuild) — Pure-C++ Posed Ray-Carved TSDF + Zero-Tear VGM Macro-DAG Build.

100% Real-LiDAR reconstruction from all 155 CyArk E57 stations (ZERO Forma cheats!):
  - Shell A (Interior Hero, 4 cm): Lanzón Gallery + 4.53 m Carved Granite Lanzón Monolith +
    Cruciform Chamber + Narrowing Acoustic Corridor + East Cross-Corridor + Entrance Stairwell
    (`res = 0.04 m`, `dyadic_depth = 9` -> 1.95 mm lattice!)
  - Shell B (Full Site Exterior + Vegetation + Crumbling Ruins, 16 cm): Building A/B/C, Circular Plaza,
    Black & White Portal, East Area Terraces, Plaza Mayor, collapsed rubble, bushes, turf & trees
    (`res = 0.16 m`, `dyadic_depth = 7` -> 7.81 mm lattice, trimming only the Lanzón interior cavity
    box so Shell A docks seamlessly into the real Building B entrance stairwell!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM

CAVE_ROOT = STUDIO_ROOT / "projects/Cave_Systems"
DERIVED_DIR = CAVE_ROOT / "raw_scans/americas/chavin_de_huantar/derived"
OUT_DIR = CAVE_ROOT / "subprojects/chavin_de_huantar/vgm_rebuild"


def _vmh2_to_part(name: str, vmh2_path: Path, *, cav_strength: float = 0.25, roughness: float = 0.88) -> dict:
    """Convert VMH2 corner mesh to indexed GLB part using TRUE photographed RGB modulated by cavity."""
    m = VGM.read_vmh2(vmh2_path)
    rgb = np.clip(m["rgb"], 0.0, 1.0)
    cav = np.clip(m["cav"], 0.18, 1.0)[:, None]
    # Gentle cavity modulation pops carved stone relief & masonry joints without muddying photographed RGB
    shade = (1.0 - cav_strength) + cav_strength * (0.55 + 0.72 * cav)
    col_lin = np.clip(rgb * shade * 1.10, 0.0, 1.0)
    # Photometric sRGB->linear curve (1.85 preserves cool stone/granite/foliage midtones under OpenPBR sunlight)
    col_gl = np.power(col_lin, 1.85)
    rgba = np.empty((len(col_gl), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(col_gl * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255
    return {
        "name": name,
        "pos_zup": m["pos"],
        "norm_zup": m["norm"],
        "color_rgba_u8": rgba,
        "base_color_factor": [1.0, 1.0, 1.0, 1.0],
        "roughness": roughness,
        "metallic": 0.0,
        "dedup": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VGM.ensure_vgm_binaries()

    lanz_vrp = DERIVED_DIR / "chavin_lanzon_15_throat.vrp1"
    site_vrp = DERIVED_DIR / "chavin_site_155.vrp1"
    assert lanz_vrp.is_file() and site_vrp.is_file(), "Run 02_extract_e57_to_vrp1.py first!"

    # =========================================================================
    # 1. HIGH-RES 3 cm SUBTERRANEAN LANZON GALLERY + MONOLITH + ENTRANCE THROAT
    # =========================================================================
    print("\n=== [1/2] Building 3 cm High-Res Lanzon Gallery + Monolith + Entrance Throat (Closed-Solid) ===", flush=True)
    lanz_vmh1 = DERIVED_DIR / "chavin_lanzon_003m.vmh1"
    r_lanz = VGM.ingest_posed_ray_tsdf(
        [lanz_vrp], lanz_vmh1,
        bbox=(-4.2, 21.8, -7.0, 6.2, 11.8, 19.6),
        res_m=0.03,
        trunc_vox=2.8,
        behind_vox=2.0,
        max_range_m=20.0,
        min_weight=0.20,
        carve_ratio=16.0,
        fill_gaps=2,
        smooth_iters=0,
        splat_dist_m=0.0,
        ground_seal=False,
        closed_solid=True,   # Seals dark stone mortar recesses watertight (0 Swiss-cheese sky leaks!)
    )
    print(r_lanz["stdout"], flush=True)

    dag_lanz = VGM.compile_vgm_dag(
        lanz_vmh1, OUT_DIR / "chavin_lanzon_003m",
        mode="broken",
        cluster_tris=2048,
        group_size=4,
        dyadic_depth=9,   # 1.95 mm step, max 64 m span
        atom_id=201,
        max_lods=6,
        prune_islands=150,
        cam_lookat=(5.5, 0.0, 14.9, 0.0, 0.0, 14.5, 45.0, 1.7777),
        phys_bubble=(0.5, 0.0, 14.2, 16.0, 0.03),
    )
    print(dag_lanz.stdout, flush=True)
    assert dag_lanz.ok, f"Lanzon DAG failed topological audit: delta={dag_lanz.delta_open_edges_root}"

    glb_lanz = VGM.export_indexed_glb(
        OUT_DIR / "chavin_lanzon_003m_lod0.glb",
        [_vmh2_to_part("chavin_lanzon_real_lidar", dag_lanz.lod0_vmh2, cav_strength=0.26, roughness=0.86)],
    )
    print(f"[GLB Lanzon 3cm LOD0] {glb_lanz['bytes']/1e6:.2f} MB | {glb_lanz['parts']}", flush=True)

    # =========================================================================
    # 2. FULL 155-STATION EXTERIOR SITE + VEGETATION + CRUMBLING RUINS (13 cm)
    # =========================================================================
    print("\n=== [2/2] Building 13 cm Full 155-Station Site + Crumbling Ruins + Vegetation ===", flush=True)
    site_vmh1 = DERIVED_DIR / "chavin_site_013m.vmh1"
    r_site = VGM.ingest_posed_ray_tsdf(
        [site_vrp], site_vmh1,
        bbox=(-10.0, 186.0, -144.0, 18.0, -4.0, 30.0),
        res_m=0.13,
        trunc_vox=3.0,
        behind_vox=1.8,
        max_range_m=58.0,
        min_weight=0.18,
        carve_ratio=14.0,
        fill_gaps=3,
        smooth_iters=0,
        splat_dist_m=5.0,
        ground_seal=True,    # Seals flat plaza/roof grazing ring gaps cleanly without sky curtains!
        closed_solid=False,
    )
    print(r_site["stdout"], flush=True)

    dag_site = VGM.compile_vgm_dag(
        site_vmh1, OUT_DIR / "chavin_site_013m",
        mode="broken",
        cluster_tris=2048,
        group_size=4,
        dyadic_depth=7,   # 7.81 mm step, max 256 m span
        atom_id=101,
        max_lods=6,
        prune_islands=120,
        trim_boxes=[(-4.0, 16.8, -6.4, 5.8, 11.8, 17.4)],
        cam_lookat=(115.0, -35.0, 42.0, 38.0, -42.0, 12.0, 42.0, 1.7777),
        phys_bubble=(20.0, -18.0, 14.0, 24.0, 0.06),
    )
    print(dag_site.stdout, flush=True)
    assert dag_site.ok, f"Site DAG failed topological audit: delta={dag_site.delta_open_edges_root}"

    glb_site_lod0 = VGM.export_indexed_glb(
        OUT_DIR / "chavin_site_013m_lod0.glb",
        [_vmh2_to_part("chavin_site_real_lidar", dag_site.lod0_vmh2, cav_strength=0.24, roughness=0.90)],
    )
    print(f"[GLB Site 13cm LOD0] {glb_site_lod0['bytes']/1e6:.2f} MB | {glb_site_lod0['parts']}", flush=True)

    glb_site_cut1 = VGM.export_indexed_glb(
        OUT_DIR / "chavin_site_013m_cut1px.glb",
        [_vmh2_to_part("chavin_site_real_lidar_cut1px", dag_site.cut1px_vmh2, cav_strength=0.24, roughness=0.90)],
    )
    print(f"[GLB Site 13cm Cut1px] {glb_site_cut1['bytes']/1e6:.2f} MB | {glb_site_cut1['parts']}", flush=True)

    summary = {
        "total_sec": round(time.perf_counter() - t0, 2),
        "lanzon_003m": {
            "open_edges_lod0": dag_lanz.open_edges_lod0,
            "open_edges_root": dag_lanz.open_edges_root,
            "delta_open_root": dag_lanz.delta_open_edges_root,
            "glb_lod0": glb_lanz,
        },
        "site_013m": {
            "open_edges_lod0": dag_site.open_edges_lod0,
            "open_edges_root": dag_site.open_edges_root,
            "delta_open_root": dag_site.delta_open_edges_root,
            "glb_lod0": glb_site_lod0,
            "glb_cut1px": glb_site_cut1,
        },
    }
    (OUT_DIR / "chavin_vgm_build_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[ALL DONE] Chavin Real-LiDAR VGM Rebuild finished in {summary['total_sec']:.2f}s!")


if __name__ == "__main__":
    main()
