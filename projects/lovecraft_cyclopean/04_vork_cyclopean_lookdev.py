#!/usr/bin/env python3
"""Stage 3: VORK 0.6.3 Ray-Traced Lookdev driven by Forma's `anchors.json` + Auto-Framing.

Zero hardcoded camera coordinates, zero manual `clip_end`, and zero wattage guessing:
- Reads `stage1_forma/anchors.json` for exact multi-module world bounding box & anchor locations.
- Frames both eye-level (`1.75 m`) and aerial shots analytically via `builder.frame_bbox_camera(...)`.
- Computes interior inverse-square point light power via `add_point_light(..., reach_m=...)`.
- Auto-scales GPU Slang depth-mist via `install_depth_mist_compositor(..., scene_radius=...)`.
- Preflights on CPU with BOTH `vork_check(..., shaders=True)` AND `audit_vork_framing(...)`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F
import vgm_core.vork_engine as V

PROJ = Path(__file__).resolve().parent
FORMA_DIR = PROJ / "stage1_forma"
OUT_DIR = PROJ / "stage3_vork"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors.json")

    b = V.VorkSceneBuilder(width=1280, height=720)

    # OpenPBR Lovecraftian Stone & Eldritch Metal Palette (use_vcol=False on all Forma GLBs!)
    b.mats.leather("v_basalt_night", "#1d272c", rough=0.80, coat=0.06, use_vcol=False)
    b.mats.leather("v_schist_slate", "#34484d", rough=0.72, coat=0.10, use_vcol=False)
    b.mats.leather("v_rlyeh_green", "#215a50", rough=0.58, coat=0.22, use_vcol=False)
    b.mats.leather("v_sandstone_old", "#5c685e", rough=0.82, coat=0.05, use_vcol=False)
    b.mats.metal("v_bronze_eldritch", "#7c7036", rough=0.34, metal=0.86, use_vcol=False)
    b.mats.metal("v_gold_cartouche", "#c4a24c", rough=0.28, metal=0.88, use_vcol=False)
    b.mats.emissive("v_abyss_phosphor", "#4af7cc", luminance=32.0, rough=0.18)
    b.mats.leather("v_desolate_plain", "#172327", rough=0.92, coat=0.04, use_vcol=False)

    # Exact Forma slot names (`lc_*`) validated across all scene GLBs before mounting!
    all_overrides = {
        "lc_basalt_night": "v_basalt_night",
        "lc_schist_slate": "v_schist_slate",
        "lc_rlyeh_green": "v_rlyeh_green",
        "lc_sandstone_old": "v_sandstone_old",
        "lc_bronze_eldritch": "v_bronze_eldritch",
        "lc_gold_cartouche": "v_gold_cartouche",
        "lc_abyss_phosphor": "v_abyss_phosphor",
    }
    module_glbs = [Path(minfo["glb"]) for minfo in anc["modules"].values()]
    F.validate_forma_material_overrides(module_glbs, all_overrides)

    # Endless desolate polar-basalt plain (2,000m x 2,000m)
    b.add_box("desolate_plain", (2000.0, 2000.0, 2.0), "v_desolate_plain", loc_bl=(0.0, 0.0, -1.0), subdiv=2)

    # Mount all modules straight from `anchors.json` (single source of truth for offsets & paths!)
    for mod_name, minfo in anc["modules"].items():
        glb = Path(minfo["glb"])
        F.mount_forma_in_vork(
            b, mod_name, glb,
            materials=all_overrides,
            allow_unused_overrides=True,
            loc_bl=tuple(minfo["offset_forma"]),
        )

    # Polar/R'lyeh lighting using physical `reach_m` inverse-square calculation at anchors!
    b.add_env_light("polar_sky", "#213a42", energy=0.95)
    b.add_sun_light("polar_sun", (-240.0, -165.0, 145.0), (0.0, 0.0, 36.0), color_hex="#dcf2e8", energy=4.5, angle=0.045)
    b.add_sun_light("polar_rim", (210.0, 180.0, 120.0), (0.0, 0.0, 48.0), color_hex="#4ea2a8", energy=0.75, angle=0.14)

    core_pos = tuple(anc["anchors"]["godel_core"]["pos_forma"])
    portal_pos = tuple(anc["anchors"]["rlyeh_portal"]["pos_forma"])
    b.add_point_light("abyss_core_light", core_pos, color_hex="#3df7c8", reach_m=32.0, target_irradiance=8.3, radius=4.0)
    b.add_point_light(
        "rlyeh_portal_light",
        (portal_pos[0], portal_pos[1] - 6.0, portal_pos[2] + 2.0),
        color_hex="#f0cf64", reach_m=20.0, target_irradiance=8.0, radius=2.5,
    )

    # Scale-aware GPU Slang polar depth-mist compositor derived from construct radius
    b.install_depth_mist_compositor(
        mist_hex="#182a2f",
        mist_strength=0.42,
        vignette=0.16,
        scene_radius=float(anc["radius_xy_m"]),
    )

    # Analytically auto-framed cameras using exact module bounds from `anchors.json` (zero hardcoded boxes!)
    core_modules = [
        "star_rampart_citadel",
        "elder_conical_spires",
        "escher_godel_bridges",
        "rlyeh_cylinder_sanctum",
        "godelian_strange_loop_core",
    ]
    core_min, core_max = F.compute_modules_bbox(anc, core_modules)
    cam_eye = b.frame_bbox_camera(
        "cam_eye_240m", core_min, core_max,
        azimuth_deg=-83.0, eye_z_bl=1.75, lens=22.0, margin=0.09,
    )
    cam_air = b.frame_bbox_camera(
        "cam_aerial_512ft", anc["bbox_min_forma"], anc["bbox_max_forma"],
        azimuth_deg=-52.0, elevation_deg=26.0, lens=22.0, margin=0.08,
    )
    print(f"[auto-frame] eye={cam_eye}")
    print(f"[auto-frame] aerial={cam_air}")

    doc = b.build_scene_dict("cam_aerial_512ft", bg_hex="#132226")
    scene_json = b.write_packed(doc, OUT_DIR, "lovecraft_cyclopean")

    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    if not chk.get("ok", True):
        raise RuntimeError(f"vork_check failed: {chk}")

    # CPU framing audit BEFORE spending a millisecond on the GPU!
    for cname, nodes in (
        ("cam_eye_240m", ["rlyeh_cylinder_sanctum", "elder_conical_spires"]),
        ("cam_aerial_512ft", ["rlyeh_cylinder_sanctum", "elder_conical_spires", "star_rampart_citadel"]),
    ):
        aud = V.audit_vork_framing(scene_json, nodes, camera=cname, min_inside=0.92)
        print(f"[framing audit {cname}] violations={len(aud['violations'])}")
        assert not aud["violations"], f"Framing audit failed for {cname}: {aud['violations']}"

    probes = [
        ("I. VORK Auto-Framed Eye-Level (1.75m, 512ft Scale)", "0/1", "cam_eye_240m"),
        ("II. VORK Auto-Framed Aerial (156m / 512ft Monument)", "0/1", "cam_aerial_512ft"),
    ]
    strip_path = V.run_vork_probes(
        b, doc, probes, OUT_DIR,
        slug="cyclopean_vork", profile="std/final", samples=64, cols=2,
    )
    dt = time.perf_counter() - t0
    print(f"VORK ray-traced lookdev complete in {dt:.2f}s -> {strip_path}")


if __name__ == "__main__":
    main()
