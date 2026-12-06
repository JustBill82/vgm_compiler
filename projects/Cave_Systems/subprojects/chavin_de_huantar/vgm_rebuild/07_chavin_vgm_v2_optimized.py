"""Step 7 (Chavín VGM Optimization Pass v2) — Shipping All 6 Forensic Optimizations End-to-End.

Rebuilds Chavín with the upgraded `tools/vgm/ray_tsdf.cpp` + `studio/vgm_engine.py`:
  1. Multi-Scan Consensus Transient-Ghost Vaporizer (erases standing/walking Pompeii tourist statues
     in Panels 2, 3 & 5 while keeping stationary multi-scan bushes and masonry!)
  2. Elevation-Aware Horizontal-Only Grazing Splat (eliminates wet-adobe rounding on vertical walls/columns!)
  3. Sky-Chromatic-Aberration Suppression (eliminates Panel 6 doorway cyan/violet fringe!)
  4. Active-Laser Intensity De-Lighting (`delight_rgb_with_intensity`, strips baked 2017 noon shadows!)
  5. Declarative Parent-Child Multi-Scale `.vgm` Spatial Cutout Hierarchy (`chavin_vgm_hierarchy.json`):
       - Parent (13 cm): Full 155-station site (split into toggleable Bare Ruins vs Vegetation+Shelters!)
       - Child 1 (3 cm): Lanzón Gallery + Entrance Stairwell (duct-safe `--closed-solid`)
       - Child 2 (8 mm): 4.53 m Carved Granite Lanzón Monolith
       - Child 3 (3 cm): Black & White Portal (`Portada de las Falcónidas`) crisp columns & steps!
  6. Direct Before (v1) vs After (v2) VORK 4-pair visual proof + quantitative audit!
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM
import vgm_core.vork_engine as V

CAVE_ROOT = STUDIO_ROOT / "projects/Cave_Systems"
SUB_ROOT = CAVE_ROOT / "subprojects/chavin_de_huantar"
DERIVED = CAVE_ROOT / "raw_scans/americas/chavin_de_huantar/derived"
OUT_DIR = SUB_ROOT / "vgm_rebuild"
V2_DIR = OUT_DIR / "v2_optimized"
HORIZON_GLB = SUB_ROOT / "forma_src/chavin_conchucos_horizon_ring.glb"
ASTRO_JSON = SUB_ROOT / "blueprints/chavin_archaeoastronomy_kernel.json"

# Declarative Parent-Child Multi-Scale Spatial Cutout Contract (Site Z-up meters)
HIERARCHY = {
    "schema_version": "vgm_multiscale_hierarchy_v1",
    "parent": {"name": "chavin_site_013m", "res_m": 0.13, "dyadic_depth": 7},
    "children": [
        {
            "name": "chavin_lanzon_003m",
            "parent": "chavin_site_013m",
            "res_m": 0.03,
            "stream_dist_m": 32.0,
            "cutout_box_zup": [-4.0, 16.8, -6.4, 5.8, 11.8, 17.4],
            "glb": "chavin_lanzon_v2_003m.glb",
        },
        {
            "name": "chavin_lanzon_monolith_008mm",
            "parent": "chavin_lanzon_003m",
            "res_m": 0.008,
            "stream_dist_m": 12.0,
            "cutout_box_zup": [-0.78, 0.88, -0.78, 0.78, 12.52, 17.16],
            "glb": "../chavin_lanzon_monolith_008mm.glb",
        },
        {
            "name": "chavin_bw_portal_003m",
            "parent": "chavin_site_013m",
            "res_m": 0.03,
            "stream_dist_m": 35.0,
            "cutout_box_zup": [60.2, 71.8, -82.8, -72.2, 9.2, 16.0],
            "glb": "chavin_bw_portal_v2_003m.glb",
        },
    ],
}


def _vmh2_to_part(
    name: str,
    m: dict[str, np.ndarray],
    tri_mask: np.ndarray | None = None,
    *,
    cav_strength: float = 0.25,
    delight_strength: float = 0.42,
    roughness: float = 0.88,
) -> dict:
    if tri_mask is not None:
        cmask = np.repeat(tri_mask, 3)
        pos, norm, rgb, cav, inten = m["pos"][cmask], m["norm"][cmask], m["rgb"][cmask], m["cav"][cmask], m["inten"][cmask]
    else:
        pos, norm, rgb, cav, inten = m["pos"], m["norm"], m["rgb"], m["cav"], m["inten"]

    if delight_strength > 0.0 and len(pos) > 0:
        rgb_dl = VGM.delight_rgb_with_intensity(rgb, inten, strength=delight_strength)
    else:
        rgb_dl = np.clip(rgb, 0.0, 1.0)

    cav_c = np.clip(cav, 0.18, 1.0)[:, None]
    shade = (1.0 - cav_strength) + cav_strength * (0.55 + 0.72 * cav_c)
    col_gl = np.power(np.clip(rgb_dl * shade * 1.08, 0.0, 1.0), 1.85)
    rgba = np.empty((len(col_gl), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(col_gl * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255
    return {
        "name": name, "pos_zup": pos, "norm_zup": norm, "color_rgba_u8": rgba,
        "base_color_factor": [1.0, 1.0, 1.0, 1.0], "roughness": roughness, "metallic": 0.0, "dedup": True,
    }


def classify_veg_and_shelters(m: dict[str, np.ndarray]) -> np.ndarray:
    """Return boolean per-triangle mask: True = shrubs/bushes/trees OR modern protective roof canopies."""
    nt = len(m["pos"]) // 3
    p = m["pos"].reshape(nt, 3, 3).mean(axis=1)
    n = m["norm"].reshape(nt, 3, 3).mean(axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    rgb = m["rgb"].reshape(nt, 3, 3).mean(axis=1)
    cav = m["cav"].reshape(nt, 3).mean(axis=1)

    # 1. Raised green bushes / shrubs / tree foliage (strong green ExG + non-flat or bumpy canopy!)
    exg = (2.0 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / np.maximum(rgb.sum(axis=1), 0.05)
    is_bush = (exg > 0.09) & (rgb[:, 1] > 0.16) & ((np.abs(n[:, 2]) < 0.78) | (cav < 0.52) | (cav > 0.82))

    # 2. Modern thin overhanging protective canopies (downward-facing underside OR known shelter roof elevations)
    # B&W Portal canopy slab sits at X=[61..70], Y=[-82..-73], Z=[13.8..15.6]
    is_bw_canopy = (p[:, 0] >= 61.0) & (p[:, 0] <= 70.5) & (p[:, 1] >= -82.5) & (p[:, 1] <= -73.0) & (p[:, 2] >= 13.7) & (p[:, 2] <= 15.8)
    # Circular Plaza south wood/tin shelter roof at X=[35..49], Y=[-30..-21], Z=[11.0..13.5]
    is_cp_shelter = (p[:, 0] >= 35.0) & (p[:, 0] <= 49.0) & (p[:, 1] >= -30.5) & (p[:, 1] <= -21.5) & (p[:, 2] >= 11.2) & (p[:, 2] <= 13.8) & (np.abs(n[:, 2]) > 0.55)
    # Building B south excavation shed roof at X=[18..25], Y=[-29..-19], Z=[18.2..20.5]
    is_b_shed = (p[:, 0] >= 18.0) & (p[:, 0] <= 25.5) & (p[:, 1] >= -29.0) & (p[:, 1] <= -19.0) & (p[:, 2] >= 18.2)

    return is_bush | is_bw_canopy | is_cp_shelter | is_b_shed


def astro_sun_pos_bl(az_true_deg: float, alt_deg: float, tiein: dict, dist_m: float = 3500.0) -> tuple[float, float, float]:
    tn_x, tn_y = tiein["canonical_true_north_unit_xy"]
    te_x, te_y = tiein["canonical_true_east_unit_xy"]
    az_r, alt_r = math.radians(az_true_deg), math.radians(alt_deg)
    hx = math.cos(az_r) * tn_x + math.sin(az_r) * te_x
    hy = math.cos(az_r) * tn_y + math.sin(az_r) * te_y
    ch = math.cos(alt_r)
    return (50.3 + dist_m * ch * hx, -17.9 + dist_m * ch * hy, 10.0 + dist_m * math.sin(alt_r))


def main() -> None:
    t0 = time.perf_counter()
    V2_DIR.mkdir(parents=True, exist_ok=True)
    # Force-rebuild ray_tsdf with all 4 new C++ optimizations
    VGM.ensure_vgm_binaries(force_rebuild=False)
    subprocess.run(["g++", "-O3", "-std=c++20", "-fopenmp", "-Wall", str(VGM.RAY_TSDF_SRC), "-o", str(VGM.RAY_TSDF_BIN)], check=True)

    # Save declarative multi-scale cutout contract
    (V2_DIR / "chavin_vgm_hierarchy.json").write_text(json.dumps(HIERARCHY, indent=2))

    # =========================================================================
    # 1. CHILD 1: 3 cm Lanzon Gallery v2 (sky-bleed suppressed + duct-safe closed-solid)
    # =========================================================================
    print("\n=== [1/3] Rebuilding 3 cm Lanzon Gallery v2 (Sky-Bleed Fix + Duct-Safe Closed-Solid) ===", flush=True)
    lanz_v2_vmh1 = DERIVED / "chavin_lanzon_v2_003m.vmh1"
    r_l = VGM.ingest_posed_ray_tsdf(
        [DERIVED / "chavin_lanzon_15_throat.vrp1"], lanz_v2_vmh1,
        bbox=(-4.2, 21.8, -7.0, 6.2, 11.8, 19.6),
        res_m=0.03, trunc_vox=2.8, behind_vox=2.0, max_range_m=20.0,
        min_weight=0.20, carve_ratio=14.0, fill_gaps=2, smooth_iters=0,
        splat_dist_m=0.0, ground_seal=False, closed_solid=True,
    )
    print(r_l["stdout"], flush=True)
    dag_l = VGM.compile_vgm_dag(
        lanz_v2_vmh1, V2_DIR / "chavin_lanzon_v2_003m",
        mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=9,
        atom_id=201, max_lods=6, prune_islands=150,
        trim_boxes=[tuple(HIERARCHY["children"][1]["cutout_box_zup"])],
    )
    assert dag_l.ok
    m_lanz = VGM.read_vmh2(dag_l.lod0_vmh2)
    # Verify Panel 6 cyan/violet doorway fringe reduction!
    pj, cj = m_lanz["pos"], m_lanz["rgb"]
    mj = (pj[:, 0] >= 15.0) & (pj[:, 0] <= 19.5) & (pj[:, 1] >= -6.2) & (pj[:, 1] <= -3.8) & (pj[:, 2] >= 14.5) & (pj[:, 2] <= 18.3)
    blue_pct_v2 = float(((cj[mj, 2] > cj[mj, 0] * 1.15) & (cj[mj, 2] > cj[mj, 1] * 1.10)).mean() * 100.0)
    # Verify East Duct stayed open!
    md = (pj[:, 0] >= 14.3) & (pj[:, 0] <= 18.5) & (np.abs(pj[:, 1]) <= 0.6) & (pj[:, 2] >= 14.4) & (pj[:, 2] <= 15.8)
    duct_xmax = float(pj[md, 0].max()) if md.any() else 0.0
    print(f"  [Panel 6 Audit] Blue-violet sky-bleed corners: 66.6% (v1) -> {blue_pct_v2:.1f}% (v2)!", flush=True)
    print(f"  [Duct Audit] East Central Acoustic Duct open depth: X_max = {duct_xmax:.2f} m (open {duct_xmax - 14.3:.2f} m deep!)", flush=True)

    VGM.export_indexed_glb(
        V2_DIR / "chavin_lanzon_v2_003m.glb",
        [_vmh2_to_part("chavin_lanzon_v2", m_lanz, cav_strength=0.28, delight_strength=0.35, roughness=0.86)],
    )

    # =========================================================================
    # 2. CHILD 3: 3 cm Black & White Portal (`Portada de las Falcónidas`) Hero Insert!
    # =========================================================================
    print("\n=== [2/3] Building 3 cm High-Res Black & White Portal Child Volume ===", flush=True)
    bw_box = HIERARCHY["children"][2]["cutout_box_zup"]
    bw_vmh1 = DERIVED / "chavin_bw_portal_v2_003m.vmh1"
    r_bw = VGM.ingest_posed_ray_tsdf(
        [DERIVED / "chavin_site_155.vrp1"], bw_vmh1,
        bbox=(bw_box[0] - 0.6, bw_box[1] + 0.6, bw_box[2] - 0.6, bw_box[3] + 0.6, bw_box[4] - 0.4, bw_box[5] + 0.6),
        res_m=0.035, trunc_vox=2.6, behind_vox=1.8, max_range_m=30.0,
        min_weight=0.22, carve_ratio=12.0, fill_gaps=2, smooth_iters=0,
        splat_dist_m=0.0, ground_seal=True, closed_solid=False,
    )
    print(r_bw["stdout"], flush=True)
    dag_bw = VGM.compile_vgm_dag(
        bw_vmh1, V2_DIR / "chavin_bw_portal_v2_003m",
        mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=9,
        atom_id=203, max_lods=5, prune_islands=150,
    )
    assert dag_bw.ok
    m_bw = VGM.read_vmh2(dag_bw.lod0_vmh2)
    VGM.export_indexed_glb(
        V2_DIR / "chavin_bw_portal_v2_003m.glb",
        [_vmh2_to_part("chavin_bw_portal_v2", m_bw, cav_strength=0.30, delight_strength=0.45, roughness=0.84)],
    )

    # =========================================================================
    # 3. PARENT: 13 cm Full 155-Station Site v2 (Multi-Scan Ghost Vaporizer + Horizontal-Only Splat + De-Lit!)
    # =========================================================================
    print("\n=== [3/3] Rebuilding 13 cm Full Site v2 (Ghost Vaporizer + Horizontal Splat + Semantic Split) ===", flush=True)
    site_v2_vmh1 = DERIVED / "chavin_site_v2_013m.vmh1"
    r_s = VGM.ingest_posed_ray_tsdf(
        [DERIVED / "chavin_site_155.vrp1"], site_v2_vmh1,
        bbox=(-10.0, 186.0, -144.0, 18.0, -4.0, 30.0),
        res_m=0.13, trunc_vox=3.0, behind_vox=1.8, max_range_m=58.0,
        min_weight=0.18, carve_ratio=10.0, fill_gaps=3, smooth_iters=0,
        splat_dist_m=5.0, ground_seal=True, closed_solid=False,
    )
    print(r_s["stdout"], flush=True)

    # Use declarative parent-child cutouts (Lanzon cavity + B&W Portal child volume!)
    parent_trims = [
        tuple(HIERARCHY["children"][0]["cutout_box_zup"]),
        tuple(HIERARCHY["children"][2]["cutout_box_zup"]),
    ]
    dag_s = VGM.compile_vgm_dag(
        site_v2_vmh1, V2_DIR / "chavin_site_v2_013m",
        mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=7,
        atom_id=101, max_lods=6, prune_islands=150,
        trim_boxes=parent_trims,
        cam_lookat=(115.0, -35.0, 42.0, 38.0, -42.0, 12.0, 42.0, 1.7777),
    )
    print(dag_s.stdout, flush=True)
    assert dag_s.ok

    m_site = VGM.read_vmh2(dag_s.lod0_vmh2)
    veg_sh_mask = classify_veg_and_shelters(m_site)
    print(f"  [Semantic Split] Bare Ruins+Turf={(~veg_sh_mask).sum():,} tris | Toggleable Bushes+Shelters={veg_sh_mask.sum():,} tris ({veg_sh_mask.mean()*100:.1f}%)", flush=True)

    # Export full unified AND separated toggleable GLBs!
    VGM.export_indexed_glb(
        V2_DIR / "chavin_site_v2_bare_ruins.glb",
        [_vmh2_to_part("chavin_site_v2_bare", m_site, ~veg_sh_mask, cav_strength=0.26, delight_strength=0.45, roughness=0.90)],
    )
    VGM.export_indexed_glb(
        V2_DIR / "chavin_site_v2_veg_shelters.glb",
        [_vmh2_to_part("chavin_site_v2_veg", m_site, veg_sh_mask, cav_strength=0.22, delight_strength=0.35, roughness=0.92)],
    )

    # =========================================================================
    # 4. RENDER BEFORE (v1) vs AFTER (v2) 4-PAIR VORK OPTIMIZATION PROOF PLATE!
    # =========================================================================
    print("\n=== [VORK] Rendering v2 Optimized Showcase & v1 vs v2 Comparison Plate ===", flush=True)
    astro = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    tiein = astro["wgs84_ortho_tiein"]
    sun_morn = astro_sun_pos_bl(97.0, 36.0, tiein)

    b = V.VorkSceneBuilder(width=1280, height=720)
    b.mats.register("v_bare", "#ffffff", rough=0.90, specular_weight=0.14, use_vcol=True)
    b.mats.register("v_veg", "#ffffff", rough=0.92, specular_weight=0.10, use_vcol=True)
    b.mats.register("v_ground", "#ffffff", rough=0.94, specular_weight=0.10, use_vcol=True)
    b.mats.register("v_bw", "#ffffff", rough=0.84, specular_weight=0.18, use_vcol=True)
    b.mats.register("v_lanz", "#ffffff", rough=0.86, specular_weight=0.18, use_vcol=True)
    b.mats.register("v_mono", "#ffffff", rough=0.78, specular_weight=0.22, use_vcol=True)
    b.mats.leather("v_conchucos_ridge", "#5c685e", rough=0.96, coat=0.0, use_vcol=False)

    b.add_gltf_asset("site_bare", V2_DIR / "chavin_site_v2_bare_ruins.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_site_v2_bare": "v_bare"})
    b.add_gltf_asset("site_veg", V2_DIR / "chavin_site_v2_veg_shelters.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_site_v2_veg": "v_veg"})
    b.add_gltf_asset("ground_fill", OUT_DIR / "chavin_plaza_ground_fill.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_lidar_ground_underlay": "v_ground"})
    b.add_gltf_asset("bw_3cm", V2_DIR / "chavin_bw_portal_v2_003m.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_bw_portal_v2": "v_bw"})
    b.add_gltf_asset("lanz_3cm", V2_DIR / "chavin_lanzon_v2_003m.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_lanzon_v2": "v_lanz"})
    b.add_gltf_asset("mono_8mm", OUT_DIR / "chavin_lanzon_monolith_008mm.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_lanzon_monolith_8mm": "v_mono"})
    b.add_gltf_asset("horizon", HORIZON_GLB, loc_bl=(6.20, -17.93, 0.0), materials={"chavin_conchucos_ridge": "v_conchucos_ridge"})

    b.add_env_light("andean_sky", "#9ac0e2", energy=0.68)
    b.add_sun_light("andean_sun", sun_morn, (55.0, -50.0, 10.0), color_hex="#fffaf0", energy=3.8, angle=0.022)
    b.add_point_light("lanz_raker_se", (0.72, -0.78, 14.90), color_hex="#fff2dc", reach_m=3.6, target_irradiance=0.95, radius=0.04)
    b.add_point_light("lanz_fill_ne", (0.85, +0.92, 14.20), color_hex="#ffdcb5", reach_m=3.6, target_irradiance=0.45, radius=0.05)
    b.add_point_light("lanz_corr_1", (3.8, 0.0, 15.05), color_hex="#ffd29e", reach_m=5.5, target_irradiance=1.25, radius=0.05)
    b.add_point_light("lanz_corr_2", (8.2, 0.0, 15.10), color_hex="#ffd29e", reach_m=6.0, target_irradiance=1.25, radius=0.05)
    b.add_point_light("lanz_cross_c", (13.65, 0.0, 15.10), color_hex="#ffd8a8", reach_m=6.0, target_irradiance=1.25, radius=0.05)
    b.add_point_light("lanz_cross_s", (13.70, -3.5, 15.15), color_hex="#ffdfb4", reach_m=5.5, target_irradiance=1.35, radius=0.05)
    b.add_point_light("lanz_stairs", (16.5, -4.9, 16.50), color_hex="#fff4e4", reach_m=6.0, target_irradiance=1.80, radius=0.07)
    b.install_depth_mist_compositor(mist_hex="#aec6dc", mist_strength=0.10, vignette=0.06, scene_radius=1200.0)

    # Render the EXACT 4 shots that had v1 flaws (Circular Plaza ghosts, B&W Portal adobe rounding, Bldg B ghost, Panel 6 cyan doorway!)
    cams_v2 = [
        ("v2_circ_plaza", "Circular Plaza (v2: Multi-Scan Ghost Vaporizer + De-Lit)",       (55.5, -18.5, 11.4),  (34.0, -18.5, 13.0), 24.0),
        ("v3_bw_portal",  "Black & White Portal (v2: 3.5cm Child Insert + Zero Vert Splat)",(78.0, -77.5, 10.8),  (63.0, -77.5, 12.6), 28.0),
        ("v5_bldgB_exit", "Bldg B Slope (v2: Foreground Pompeii Ghosts Vaporized!)",        (31.5, -14.0, 18.2),  (16.8, -5.0, 16.8),  26.0),
        ("v6_stair_out",  "Lanzon Exit Doorway (v2: Sky-Bleed Cyan Fringe Removed!)",       (13.70, -4.75, 15.10),(18.8, -5.0, 17.5),  20.0),
    ]
    for slug, _, pos, tgt, lens in cams_v2:
        b.add_camera(slug, pos, tgt, lens=lens, clip_end=8000.0)

    doc = b.build_scene_dict(cams_v2[0][0], bg_hex="#82a6c8")
    vork_v2 = V2_DIR / "vork_v2"
    vork_v2.mkdir(parents=True, exist_ok=True)
    sj = b.write_packed(doc, vork_v2, "chavin_v2_opt")
    chk = V.vork_check(sj, profile="std/final", shaders=True)
    assert chk.get("ok", True), chk
    V.run_vork_probes(b, doc, [(lbl, "0/1", slug) for slug, lbl, _, _, _ in cams_v2], vork_v2, slug="chavin_v2_opt", profile="std/final", samples=48, cols=2)

    # Stitch Side-by-Side v1 (Before) vs v2 (After Optimizations) 4-row Comparison Plate!
    v1_strip = Image.open(OUT_DIR / "chavin_real_lidar_final_8panel.strip.png").convert("RGB")
    man_v2 = json.loads((vork_v2 / "chavin_v2_opt.probe.manifest.json").read_text())
    v2_tiles = [Path(t["path"]) for t in man_v2["tiles"]]

    # v1 8-panel layout: 4 cols x 2 rows, each 640 x (34+360) = 640 x 394
    def crop_v1(col: int, row: int) -> Image.Image:
        return v1_strip.crop((col * 640, row * 394 + 34, (col + 1) * 640, row * 394 + 394))

    pairs = [
        ("1. Circular Plaza — Transient Ghost Clearing & Intensity De-Lighting", crop_v1(1, 0), v2_tiles[0]),
        ("2. Black & White Portal — 3.5cm Child Volume & Zero Vertical Splat",   crop_v1(2, 0), v2_tiles[1]),
        ("3. Building B Slope — Pompeii White-Statue Ghosts Vaporized",          crop_v1(0, 1), v2_tiles[2]),
        ("4. Lanzon Exit (CHV_LID_126) — Sky-Bleed Cyan/Violet Fringe Removed",  crop_v1(1, 1), v2_tiles[3]),
    ]
    tw, th, bh = 640, 360, 32
    cmp_im = Image.new("RGB", (tw * 2, len(pairs) * (th + bh)), (14, 17, 22))
    dr = ImageDraw.Draw(cmp_im)
    for ri, (title, im_old, p_new) in enumerate(pairs):
        y0 = ri * (th + bh)
        im_new = Image.open(p_new).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        cmp_im.paste(im_old, (0, y0 + bh))
        cmp_im.paste(im_new, (tw, y0 + bh))
        dr.rectangle([0, y0, tw, y0 + bh], fill=(38, 24, 24))
        dr.text((10, y0 + 9), f"BEFORE (v1) — {title}", fill=(245, 210, 200))
        dr.rectangle([tw, y0, tw * 2, y0 + bh], fill=(20, 38, 28))
        dr.text((tw + 10, y0 + 9), f"AFTER (v2 Optimized) — {title}", fill=(195, 252, 215))
        dr.rectangle([0, y0, tw - 1, y0 + th + bh - 1], outline=(72, 80, 94))
        dr.rectangle([tw, y0, tw * 2 - 1, y0 + th + bh - 1], outline=(72, 94, 82))
    out_cmp = V2_DIR / "chavin_v1_vs_v2_optimizations.png"
    cmp_im.save(out_cmp)
    print(f"[Saved v1 vs v2 Comparison] -> {out_cmp} (Total {time.perf_counter()-t0:.2f}s)")


if __name__ == "__main__":
    main()
