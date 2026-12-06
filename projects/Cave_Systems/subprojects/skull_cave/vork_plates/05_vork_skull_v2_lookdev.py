"""Step 5 (Skull Cave — Lava Beds National Monument, CA):
VORK 0.6.3 Ray-Traced Textured Lookdev & Geophysical Forensics (`05_vork_skull_v2_lookdev.py`).

Mounts our textured real-LiDAR + NASA TubeX Riegl VZ-400 TLS + strict-manifold Forma v2 digital twin:
  - Scene A (Explorable Hero):
      * `skull_v2_surface_inner.glb` (1.0 m OpenTopography LAZ collapse trenches, textured basalt)
      * `skull_airborne_outer_2400m.glb` (2,400 m Modoc volcanic plain skirt)
      * `skull_cascade_modoc_horizon_ring.glb` (100 km Schonchin Butte / Medicine Lake / Mt. Shasta ring)
      * `skull_v2_tls_vault.glb` (1.095B-pt NASA Riegl VZ-400 multi-level basalt/red-tuff/ice cavern)
      * `skull_v2_forma_craft.glb` (strict-manifold stairs, deck, mirror ice sheet, dual-emitter torches)
  - Scene B (Geological Cutaway + Geophysics):
      * `skull_v2_surface_cutaway.glb` + `skull_v2_tls_vault_cutaway.glb` + `skull_v2_geophysics_overlay.glb`
        (Esmaeili 2020 100 MHz GPR velocity transects 0.11->0.14 m/ns + Bell 2022 +40m N Twin Tube)

Passes CPU shift-left gates (`audit_roughness_contrast`, `vork_check(..., shaders=True)`),
renders sequentially on the single 8 GB RX 7600, and combines all 6 plates into
`vork_plates/skull_cave_v2_master.probe.strip.png`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F
import vgm_core.vork_engine as V

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "skull_cave"
FORMA_DIR = SUB_ROOT / "forma_src"
VORK_DIR = SUB_ROOT / "vork_plates"


def add_common_env_and_lights(b: V.VorkSceneBuilder, anc: dict, *, cutaway: bool = False) -> None:
    """High-desert California sun + Cascade sky + physical inverse-square subterranean lighting."""
    b.add_env_light("high_desert_sky", "#5a7ca0", energy=0.85)
    # Crisp late-afternoon California sun from SW illuminating the west collapse trench & east portal arch!
    b.add_sun_light("california_sun", (-1600.0, -1100.0, 1450.0), (40.0, 0.0, -10.0), color_hex="#fff0d6", energy=3.8, angle=0.025)

    vmeta = anc["skull_v2_meta"]["vault"]
    ice_z = vmeta["ice_z"]

    # Cool blue daylight pouring into the 21m x 15m upper basalt mouth from the west collapse trench
    b.add_point_light("portal_daylight_bounce", (16.0, 13.5, -11.5), color_hex="#9cc8ee", reach_m=50.0, target_irradiance=9.5, radius=2.4)
    # Moody warm explorer lantern stations along the real Riegl TLS upper vault centerline
    b.add_point_light("upper_vault_lantern_1", (38.0, 17.5, -13.0), color_hex="#ffba6e", reach_m=42.0, target_irradiance=6.8, radius=0.45)
    b.add_point_light("upper_vault_lantern_2", (66.0, 17.5, -13.5), color_hex="#ffb464", reach_m=42.0, target_irradiance=6.2, radius=0.45)
    b.add_point_light("upper_vault_lantern_3", (98.0, 13.0, -13.5), color_hex="#ffad58", reach_m=40.0, target_irradiance=5.8, radius=0.45)

    # Balanced resinous torch lights in the lower ice cavern & descent pit (no red-tuff blowout)
    for ti, (tx, ty, tz) in enumerate(anc["skull_v2_meta"]["torch_lights_bl"]):
        # Nudge slightly north of south red-tuff wall to avoid close-range hotspot clipping
        b.add_point_light(
            f"torch_bounce_{ti}",
            (tx, ty + 0.35, tz + 0.40),
            color_hex="#ff9a38",
            reach_m=24.0,
            target_irradiance=5.6,
            radius=0.22,
        )
    # Cold-air ice-chamber ambient fill off the permanent subterranean ice floors
    b.add_point_light("east_ice_cold_fill", (151.0, 6.8, ice_z + 3.6), color_hex="#86c6e4", reach_m=28.0, target_irradiance=3.6, radius=1.2)
    b.add_point_light("west_ice_cold_fill", (71.0, 11.2, -33.6), color_hex="#7cc0e0", reach_m=26.0, target_irradiance=4.8, radius=1.0)

    if cutaway:
        # Soft geological diagram fill from south so stacked upper/lower TLS profiles read with crisp 3D volume
        b.add_point_light("cutaway_diag_fill_w", (45.0, -36.0, -12.0), color_hex="#d6dfea", reach_m=95.0, target_irradiance=7.5, radius=6.0)
        b.add_point_light("cutaway_diag_fill_e", (128.0, -36.0, -22.0), color_hex="#c8dcf0", reach_m=95.0, target_irradiance=7.0, radius=6.0)


def register_craft_and_bg_mats(b: V.VorkSceneBuilder) -> tuple[dict[str, str], dict[str, str]]:
    """Register OpenPBR materials for Forma craft, outer plain, horizon ring, and geophysical overlays."""
    b.mats.leather("v_outer_basalt", "#4a423a", rough=0.92, coat=0.02, use_vcol=False)
    b.mats.leather("v_cascade_horizon", "#5c605a", rough=0.95, coat=0.0, use_vcol=False)
    b.mats.metal("v_ice_mirror", "#92c8dc", rough=0.06, metal=0.45, use_vcol=False)
    b.mats.leather("v_stair_timber", "#5e4732", rough=0.80, coat=0.04, use_vcol=False)
    b.mats.metal("v_handrail_steel", "#40464d", rough=0.48, metal=0.58, use_vcol=False)
    b.mats.dual_emitter_mesh("v_torch_flame", "#ff9e38", luminance=2.4, rough=0.18)

    # Shift-left material contrast audit: dry basalt/timber (>=0.80) vs perennial ice (0.06) -> Delta-R = 0.74 >= 0.55!
    rc = b.mats.audit_roughness_contrast(
        ["v_outer_basalt", "v_stair_timber"],
        ["v_ice_mirror"],
        min_delta_r=0.55,
    )
    print(f"  [Roughness Contrast Gate] ok={rc.get('ok')} delta_r={rc.get('delta_r')}")
    assert rc.get("ok", True), rc

    craft_mats = {
        "skull_portal_basalt_apron": "v_outer_basalt",
        "skull_perennial_ice": "v_ice_mirror",
        "skull_stair_timber": "v_stair_timber",
        "skull_handrail_steel": "v_handrail_steel",
        "skull_torch_flame": "v_torch_flame",
    }

    b.mats.dual_emitter_mesh("v_gpr_slow", "#32b0ff", luminance=2.2, rough=0.30)
    b.mats.dual_emitter_mesh("v_gpr_mid", "#38e89e", luminance=2.2, rough=0.30)
    b.mats.dual_emitter_mesh("v_gpr_fast", "#ffd23f", luminance=2.2, rough=0.30)
    b.mats.dual_emitter_mesh("v_twin_tube", "#ff5252", luminance=2.1, rough=0.35)
    geo_mats = {
        "gpr_v011_012": "v_gpr_slow",
        "gpr_v0135": "v_gpr_mid",
        "gpr_v014": "v_gpr_fast",
        "bell_2022_twin_tube_anomaly": "v_twin_tube",
    }
    return craft_mats, geo_mats


def add_vista_cam(b: V.VorkSceneBuilder, v_by_slug: dict, slug: str, lens: float) -> None:
    v = v_by_slug[slug]
    pos = list(v["forma_bl"]["pos"])
    pos[2] += float(v["eye_height"])
    tgt = list(v["forma_bl"]["target"])
    b.add_camera(slug, tuple(pos), tuple(tgt), lens=lens, clip_end=9000.0)


def run_scene_pass(
    anc: dict,
    *,
    cutaway: bool,
    geophysics: bool,
    probes: list[tuple[str, str, str]],
    slug: str,
) -> Path:
    b = V.VorkSceneBuilder(width=1280, height=720)
    craft_mats, geo_mats = register_craft_and_bg_mats(b)

    # Mount real textured surface DEM (preserving embedded 1024px albedo+normal+roughness!)
    surf_glb = FORMA_DIR / ("skull_v2_surface_cutaway.glb" if cutaway else "skull_v2_surface_inner.glb")
    vault_glb = FORMA_DIR / ("skull_v2_tls_vault_cutaway.glb" if cutaway else "skull_v2_tls_vault.glb")

    b.add_gltf_asset("skull_surface_inner", surf_glb, loc_bl=(0.0, 0.0, 0.0))
    b.add_gltf_asset("skull_tls_vault", vault_glb, loc_bl=(0.0, 0.0, 0.0))
    b.add_gltf_asset("skull_outer_2400m", FORMA_DIR / "skull_airborne_outer_2400m.glb", loc_bl=(0.0, 0.0, 0.0))
    b.add_gltf_asset("skull_cascade_horizon", FORMA_DIR / "skull_cascade_modoc_horizon_ring.glb", loc_bl=(0.0, 0.0, 0.0))
    F.mount_forma_in_vork(b, "skull_forma_craft", FORMA_DIR / "skull_v2_forma_craft.glb", materials=craft_mats, loc_bl=(0.0, 0.0, 0.0))
    if geophysics:
        F.mount_forma_in_vork(b, "skull_geophysics", FORMA_DIR / "skull_v2_geophysics_overlay.glb", materials=geo_mats, loc_bl=(0.0, 0.0, 0.0))

    add_common_env_and_lights(b, anc, cutaway=cutaway)
    b.install_depth_mist_compositor(mist_hex="#5d7388" if not cutaway else "#1c2836", mist_strength=0.14, vignette=0.12, scene_radius=1200.0)

    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    for _, _, cam_slug in probes:
        lens = 22.0 if "vault" in cam_slug or "ice" in cam_slug else 28.0
        add_vista_cam(b, v_by_slug, cam_slug, lens=lens)

    doc = b.build_scene_dict(probes[0][2], bg_hex="#6888ab" if not cutaway else "#16202b")
    scene_json = b.write_packed(doc, VORK_DIR, slug)
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[{slug} vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    strip = V.run_vork_probes(b, doc, probes, VORK_DIR, slug=slug, profile="std/final", samples=48, cols=min(2, len(probes)))
    print(f"[{slug} Probes Done] {strip}")
    return Path(strip)


def main() -> None:
    t0 = time.perf_counter()
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors_v2.json")

    probes_a = [
        ("I. West Collapse Trench & Portal (OpenTopography 1m LAZ)", "0/1", "vista_01_west_trench_portal"),
        ("II. Upper Basalt Vault — Looking West to Portal (Riegl TLS)", "0/1", "vista_02_upper_vault_tls"),
        ("III. Lower Permanent Ice Floor & Red Tuff Slides (1.75m Eye)", "0/1", "vista_03_ice_floor_eye"),
        ("V. Aerial Twin Collapse Trenches & Schonchin/Shasta Horizon", "0/1", "vista_05_aerial_trenches_shasta"),
    ]
    probes_b = [
        ("IV. Geological Cutaway — 4.37m Overburden & Stacked TLS Tubes", "0/1", "vista_04_cutaway_stacked"),
    ]
    probes_c = [
        ("VI. Geophysical Overlay — Esmaeili GPR & Bell +40m Twin Tube", "0/1", "vista_06_geophysics_twin_anomaly"),
    ]

    strip_a = run_scene_pass(anc, cutaway=False, geophysics=False, probes=probes_a, slug="skull_v2_explorable")
    strip_b = run_scene_pass(anc, cutaway=True, geophysics=False, probes=probes_b, slug="skull_v2_cutaway_clean")
    strip_c = run_scene_pass(anc, cutaway=True, geophysics=True, probes=probes_c, slug="skull_v2_geophysics")

    # Combine 2x2 explorable strip + side-by-side cutaway (IV) & geophysics (VI) bottom row into 2x3 master sheet!
    im_a = Image.open(strip_a)
    im_b = Image.open(strip_b)
    im_c = Image.open(strip_c)
    half_w = im_a.width // 2
    row_h = int(round(im_b.height * half_w / im_b.width))
    im_b_r = im_b.resize((half_w, row_h), Image.Resampling.LANCZOS)
    im_c_r = im_c.resize((im_a.width - half_w, row_h), Image.Resampling.LANCZOS)

    master = Image.new("RGB", (im_a.width, im_a.height + row_h), (12, 14, 18))
    master.paste(im_a, (0, 0))
    master.paste(im_b_r, (0, im_a.height))
    master.paste(im_c_r, (half_w, im_a.height))
    out_master = VORK_DIR / "skull_cave_v2_master.probe.strip.png"
    master.save(out_master)
    print(f"\n[Skull Cave v2 Master Strip Saved] {out_master} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
