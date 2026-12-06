"""Step 13 (Chavín de Huántar) — 12-Angle Exterior & Subterranean Geometry-Anomaly Fly-Around QA.

Renders two 6-panel VORK 0.6+ OpenPBR inspection strips targeting every seam, wall batter junction,
summit structure, hanging staircase, `-4.50 deg` Plaza Mayor hinge, and subterranean corridor
T-intersection / cell mouth / stepped canal segment:
  - `vork_plates/chavin_flyaround_exterior.probe.strip.png`     (6 exterior 360 deg + seam angles)
  - `vork_plates/chavin_flyaround_subterranean.probe.strip.png` (6 subterranean interior gallery angles)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.vork_engine as V

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "chavin_de_huantar"
COND_DIR = SUB_ROOT / "conditioned_glb"
FORMA_DIR = SUB_ROOT / "forma_src"
OUT_DIR = SUB_ROOT / "vork_plates"
ASTRO_JSON = SUB_ROOT / "blueprints" / "chavin_archaeoastronomy_kernel.json"

ABOVE_GLB = COND_DIR / "chavin_v3_above_ground_textured.glb"
SUB_GLB = COND_DIR / "chavin_v3_subterranean_textured.glb"
HORIZON_GLB = FORMA_DIR / "chavin_conchucos_horizon_ring.glb"

import importlib.util
_spec = importlib.util.spec_from_file_location("lk10", OUT_DIR / "10_vork_chavin_v3_textured_lookdev.py")
_lk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lk)


def main() -> None:
    t0 = time.perf_counter()
    astro = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    tiein = astro["wgs84_ortho_tiein"]

    # =========================================================================
    # STRIP A: 6-PANEL 360-DEG EXTERIOR & SEAM FLY-AROUND
    # =========================================================================
    b_ext = V.VorkSceneBuilder(width=1280, height=720)
    b_ext.add_gltf_asset("chavin_v3_above", ABOVE_GLB, loc_bl=(0.0, 0.0, 0.0))
    b_ext.add_gltf_asset("chavin_v3_sub", SUB_GLB, loc_bl=(0.0, 0.0, 0.0))
    _lk.mount_conchucos_horizon(b_ext, tint_hex="#556157")
    b_ext.add_env_light("andean_sky", "#8ab0d4", energy=0.62)
    b_ext.add_sun_light("sun_key", _lk.astro_sun_pos_bl(110.0, 42.0, tiein), (45.0, -35.0, 12.0), color_hex="#fff2dc", energy=3.8, angle=0.03)
    b_ext.install_depth_mist_compositor(mist_hex="#9cb5ce", mist_strength=0.10, vignette=0.08, scene_radius=1200.0)

    ext_cams = [
        ("fly_sw_southwall", "1. SW Corner: Bldg A South Wall & Cabezas Clavas", (20.0, -124.0, 24.0), (34.0, -84.0, 17.5), 32.0),
        ("fly_west_rear", "2. West Rear: Bldg B Tenons & A-B Bridge Seam", (-42.0, -30.0, 30.0), (14.0, -34.0, 16.0), 28.0),
        ("fly_nw_bldgC", "3. NW Corner: Bldg C, Circular Plaza & N Terrace", (22.0, 56.0, 34.0), (38.0, -6.0, 13.0), 28.0),
        ("fly_summit_close", "4. Bldg A Summit: Ancient Crown, Twin Structs & Hanging Stairs", (76.0, -40.0, 36.0), (36.0, -60.0, 21.0), 30.0),
        ("fly_ne_hinge", "5. NE Corner: -4.5 deg Plaza Mayor Hinge & East Terraces", (196.0, -10.0, 38.0), (108.0, -62.0, 6.0), 28.0),
        ("fly_portal_seam", "6. Portal Oblique: Batter Wall, Cornice & S Hanging Stair", (72.0, -76.0, 13.0), (57.0, -59.0, 13.5), 34.0),
    ]
    for slug, _, pos, tgt, lens in ext_cams:
        b_ext.add_camera(slug, pos, tgt, lens=lens, clip_end=8000.0)

    p_ext = _lk.render_vork_batch(
        "chavin_flyaround_ext",
        b_ext,
        [(s, lbl) for s, lbl, _, _, _ in ext_cams],
        bg_hex="#82a4c6",
        samples=32,
    )
    _lk.stitch_strip(p_ext, OUT_DIR / "chavin_flyaround_exterior.probe.strip.png", cols=3)

    # =========================================================================
    # STRIP B: 6-PANEL SUBTERRANEAN GALLERY & CONDUIT FLY-AROUND
    # =========================================================================
    b_sub = V.VorkSceneBuilder(width=1280, height=720)
    b_sub.add_gltf_asset("chavin_v3_sub", SUB_GLB, loc_bl=(0.0, 0.0, 0.0))
    b_sub.add_env_light("sub_fill", "#3a342c", energy=0.14)

    # Place diagnostic warm lights inside every tested gallery so EVERY seam, lintel, & T-junction is crystal clear!
    diag_lights = [
        # Lanzon east cross-corridor & entry tunnel
        (13.7, -3.0, 15.3, 6.0, 2.0), (13.7, 0.0, 15.3, 6.0, 2.0), (13.7, 3.0, 15.3, 6.0, 2.0),
        # Doble Mensula main + cross
        (39.0, -54.0, 15.5, 8.0, 2.4), (30.0, -54.0, 15.5, 8.0, 2.6), (23.0, -54.0, 15.5, 7.0, 2.2),
        # Laberintos N-S & E-W intersections
        (13.7, -14.5, 14.3, 7.0, 2.4), (13.7, -24.0, 14.3, 7.0, 2.4), (13.7, -31.5, 14.3, 7.0, 2.2),
        # Columnas-Vigas 4-pillar hall
        (48.5, -58.0, 20.6, 10.0, 2.8), (41.0, -58.0, 20.6, 10.0, 2.6),
        # Ofrendas E-form spine & cells
        (49.5, 14.6, 10.2, 7.0, 2.4), (44.0, 14.6, 10.2, 7.0, 2.4), (37.5, 14.6, 10.2, 7.0, 2.2), (44.0, 16.8, 10.2, 6.0, 2.0),
        # Rocas stepped drainage canal
        (66.0, -14.0, 4.2, 8.0, 2.4), (52.0, -14.0, 4.8, 8.0, 2.4), (38.0, -14.0, 5.4, 8.0, 2.2),
    ]
    for li, (lx, ly, lz, reach, irr) in enumerate(diag_lights):
        b_sub.add_point_light(f"diag_lt_{li:02d}", (lx, ly, lz), color_hex="#ffd29a", reach_m=reach, target_irradiance=irr, radius=0.14)

    sub_cams = [
        ("sub_lanzon_cross", "7. Lanzon East Cross-Corridor & 3 Duct Mouths", (13.7, -4.4, 15.05), (13.7, 3.0, 15.05), 24.0),
        ("sub_doble_mensula", "8. Doble Mensula Double-Corbel & Cross Junction", (41.5, -54.0, 15.00), (24.0, -54.0, 15.00), 24.0),
        ("sub_laberintos", "9. Laberintos N-S Corridor & E-W T-Intersections", (13.7, -10.5, 14.05), (13.7, -30.0, 14.00), 24.0),
        ("sub_col_vigas", "10. Columnas-Vigas 4-Pillar Hall & West Lintel", (51.0, -58.0, 20.15), (40.0, -58.0, 20.10), 26.0),
        ("sub_ofrendas", "11. Ofrendas E-Form Spine & North Side Cell Mouths", (52.0, 14.6, 9.95), (37.5, 15.6, 9.95), 24.0),
        ("sub_rocas_canal", "12. Rocas Flowing Stepped Subterranean Canal", (70.0, -14.0, 4.05), (38.0, -14.0, 5.20), 24.0),
    ]
    for slug, _, pos, tgt, lens in sub_cams:
        b_sub.add_camera(slug, pos, tgt, lens=lens, clip_end=400.0)

    p_sub = _lk.render_vork_batch(
        "chavin_flyaround_sub",
        b_sub,
        [(s, lbl) for s, lbl, _, _, _ in sub_cams],
        bg_hex="#0a0c10",
        samples=32,
    )
    _lk.stitch_strip(p_sub, OUT_DIR / "chavin_flyaround_subterranean.probe.strip.png", cols=3)
    print(f"[Fly-Around QA Done] Rendered 12 diagnostic angles in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
