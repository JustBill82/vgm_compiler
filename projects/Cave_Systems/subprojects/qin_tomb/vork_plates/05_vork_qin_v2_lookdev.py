"""Step 5 (Qin Tomb V2) — VORK 0.6.3 Textured OpenPBR Ray-Traced Lookdev (4 Hero Plates).

Mounts `conditioned_glb/digong_palace_v2_textured.glb` natively via `add_gltf_asset(...)`
so all 6 procedural 1024x1024 albedo, tangent-space normal, roughness, and astronomical
star-map emissive maps render directly in OpenPBR. Places physical `reach_m = 8.5` warm
1950 K (`#FF9838`) point lights at every tiered Warring States / Qin bronze renyu oil lamp,
adds a subtle mercury-vapor depth-mist compositor, preflights on CPU via `vork_check`,
and renders a 4-panel 1280x720 64-spp OIDN lookdev strip covering all 6 Shiji Ch. 6 zones.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F
import vgm_core.vork_engine as V

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "qin_tomb"
FORMA_DIR = SUB_ROOT / "forma_src"
COND_GLB = SUB_ROOT / "conditioned_glb" / "digong_palace_v2_textured.glb"
OUT_DIR = SUB_ROOT / "vork_plates"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors_v2.json")

    b = V.VorkSceneBuilder(width=1280, height=720)

    # Dual-Emitter Presets: clamp camera-visible emitter meshes below tone-map white-clipping!
    #  - Renyu oil wicks preserve rich 1950 K amber chromaticity instead of clipping white
    #  - Ceiling pearls preserve warm nacreous luster (rough=0.15, coat=0.80) instead of white dots
    b.mats.dual_emitter_mesh("v_renyu_flame", "#FF7B1A", luminance=2.6, max_luminance=3.2, rough=0.18, coat=0.15)
    b.mats.dual_emitter_mesh("v_star_pearl", "#F6E2B8", luminance=1.15, max_luminance=1.8, rough=0.15, coat=0.82)

    # Shift-Left Material Contrast Invariant (CPU preflight): enforce Delta-R >= 0.55 between dry masonry & liquid mercury!
    contrast = b.mats.audit_roughness_contrast(
        ["qin_kongxinzhuan_brick", "qin_hangtu_wall"],
        ["qin_mercury_river"],
        min_delta_r=0.55,
        min_walking_r=0.75,
        max_liquid_r=0.06,
        glb_path=COND_GLB,
    )
    print(f"[Material Contrast Invariant] OK | Delta-R={contrast['delta_r']:.3f} | walk={contrast['walking_roughness']} | liq={contrast['liquid_roughness']}")

    b.add_gltf_asset(
        "digong_palace_v2_textured",
        COND_GLB,
        loc_bl=(0.0, 0.0, 0.0),
        materials={
            "qin_renyu_flame": "v_renyu_flame",
            "qin_constellation_pearl": "v_star_pearl",
        },
    )

    # Subterranean base ambience + cutaway raking key so normal reliefs & murals sing
    b.add_env_light("digong_amb", "#1a222b", energy=0.52)
    b.add_sun_light("cutaway_raking_key", (-88.0, -108.0, 82.0), (-4.0, 4.0, 3.5), color_hex="#e6d6bf", energy=1.65, angle=0.05)

    # Camera-invisible physical inverse-square 1950 K Renyu lamps carrying full room bounce (reach_m = 8.5 m)
    lamp_hex = anc.get("vork_contracts", {}).get("renyu_lamp_color_hex", "#FF9838")
    lamp_reach = float(anc.get("vork_contracts", {}).get("renyu_lamp_reach_m", 8.5))
    for idx, lp in enumerate(anc.get("renyu_lamp_lights_forma", [])):
        b.add_point_light(
            f"renyu_lamp_{idx}",
            tuple(lp),
            color_hex=lamp_hex,
            reach_m=lamp_reach,
            target_irradiance=14.0,
            radius=0.28,
        )

    # Dedicated soft gallery fills + dim 2200K recessed wall-grazer high up the eastern hangtu ramp
    b.add_point_light("east_ramp_2200k_grazer", (72.0, 0.0, 17.5), color_hex="#FFAA55", reach_m=24.0, target_irradiance=3.2, radius=1.8)
    b.add_point_light("sarcophagus_key", (-4.0, -1.5, 7.8), color_hex="#ffd29d", reach_m=15.0, target_irradiance=6.5, radius=1.0)
    b.add_point_light("east_casemate_fill", (35.5, 0.0, 3.8), color_hex="#ffb668", reach_m=11.0, target_irradiance=8.5, radius=0.6)
    b.add_point_light("north_mural_wash_w", (-16.0, 19.5, 6.2), color_hex="#ffc98a", reach_m=12.0, target_irradiance=6.0, radius=0.9)
    b.add_point_light("north_mural_wash_e", (14.0, 19.5, 6.2), color_hex="#ffc98a", reach_m=12.0, target_irradiance=6.0, radius=0.9)

    # Vertical Atmospheric Stratification: height-exponential floor vapor band (0.0-2.0 m)
    # Catches warm raking scatter around K0007 cranes & lamp pedestals while keeping 15 m star-map crisp!
    b.install_stratified_floor_mist_compositor(
        floor_mist_hex="#5c4632",
        upper_mist_hex="#101822",
        mist_start=5.0,
        mist_end=46.0,
        floor_mist_strength=0.34,
        upper_mist_strength=0.04,
        cam_eye_z=1.75,
        cam_pitch_deg=0.0,
        vfov_deg=38.0,
        floor_z=0.0,
        scale_height_m=float(anc.get("vork_contracts", {}).get("stratified_floor_mist_scale_height_m", 1.65)),
        vignette=0.14,
        scene_radius=float(anc["radius_xy_m"]),
    )

    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    cam_lenses = {
        "vista_eye_sarcophagus": 24.0,
        "vista_crossbow_mural_corridor": 26.0,
        "vista_astronomical_ceiling": 20.0,
        "vista_cutaway_overview": 28.0,
    }
    for slug, lens in cam_lenses.items():
        v = v_by_slug[slug]
        pos = list(v["forma_bl"]["pos"])
        pos[2] += float(v["eye_height"])
        tgt = list(v["forma_bl"]["target"])
        b.add_camera(slug, tuple(pos), tuple(tgt), lens=lens)

    doc = b.build_scene_dict("vista_eye_sarcophagus", bg_hex="#0c1118")
    scene_json = b.write_packed(doc, OUT_DIR, "qin_digong_v2_vork")

    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[Qin V2 vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [
        ("I. 1.75m Eye-Level — Sarcophagus, Mercury Rivers, K0007 Cranes & Murals", "0/1", "vista_eye_sarcophagus"),
        ("II. East Gate — Bronze Threshold, Crossbow Casemates & Xianyang Murals", "0/1", "vista_crossbow_mural_corridor"),
        ("III. Astronomical Vault — 28 Lunar Mansions, Ziwei Enclosure & Pearls", "0/1", "vista_astronomical_ceiling"),
        ("IV. Cutaway Overview — 140x110m Hangtu Palace & 80x50x15m Coffin Vault", "0/1", "vista_cutaway_overview"),
    ]
    strip = V.run_vork_probes(b, doc, probes, OUT_DIR, slug="qin_digong_v2", profile="std/final", samples=64, cols=2)
    print(f"[Qin V2 VORK Done] {strip} in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
