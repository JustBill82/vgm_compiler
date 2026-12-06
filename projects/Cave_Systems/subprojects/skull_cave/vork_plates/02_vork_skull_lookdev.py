"""Subproject 3 (Skull Cave — Hybrid LAZ Surface + Forma Lava Tube): VORK 0.6.3 Lookdev.

Mounts BOTH the real OpenTopography CC-BY-4.0 200x200m collapse-pit DEM
(`conditioned_glb/skull_surface_lidar_game.glb`) AND the strict-manifold Forma
stacked basalt lava tube & flat permanent ice floor (`forma_src/skull_lava_tube_forma.glb`),
validates via `vork_check(..., shaders=True)`, and renders ice-chamber eye-level +
hybrid cutaway plates in one warm VORK session.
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

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "skull_cave"
FORMA_DIR = SUB_ROOT / "forma_src"
COND_DIR = SUB_ROOT / "conditioned_glb"
OUT_DIR = SUB_ROOT / "vork_plates"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors.json")

    b = V.VorkSceneBuilder(width=1280, height=720)
    b.mats.leather("v_surface_basalt", "#4d453d", rough=0.92, coat=0.02, use_vcol=False)
    b.mats.leather("v_tube_basalt", "#292624", rough=0.88, coat=0.06, use_vcol=False)
    b.mats.leather("v_talus_basalt", "#3f3a35", rough=0.84, coat=0.04, use_vcol=False)
    b.mats.metal("v_ice_floor", "#a6d8ea", rough=0.07, metal=0.56, use_vcol=False)
    b.mats.leather("v_timber", "#6b4e33", rough=0.82, coat=0.02, use_vcol=False)
    b.mats.emissive("v_torch", "#ff9d3b", luminance=30.0, rough=0.16)

    F.mount_forma_in_vork(
        b, "skull_surface_lidar", COND_DIR / "skull_surface_lidar_game.glb",
        materials={"DefaultMaterial": "v_surface_basalt"}, loc_bl=(0.0, 0.0, 0.0),
    )
    F.mount_forma_in_vork(
        b, "skull_lava_tube_forma", FORMA_DIR / "skull_lava_tube_forma.glb",
        materials={
            "skull_vesicular_basalt": "v_tube_basalt",
            "skull_basalt_talus": "v_talus_basalt",
            "skull_permanent_ice": "v_ice_floor",
            "skull_catwalk_timber": "v_timber",
            "skull_torch_ember": "v_torch",
        },
        loc_bl=(0.0, 0.0, 0.0),
    )

    # High-desert sunlit basalt plain + subterranean cold-air ice bounce + resinous torch lights
    b.add_env_light("high_desert_sky", "#364b5c", energy=0.72)
    b.add_sun_light("california_sun", (120.0, -80.0, 140.0), (5.0, 35.0, -12.0), color_hex="#fff0d8", energy=3.4, angle=0.04)

    dm = anc["lidar_dem_meta"]
    px, py, pz = dm["pit_local_x"], dm["pit_local_y"], dm["pit_depth_m"]
    b.add_point_light("skylight_bounce", (px, py + 12.0, pz - 4.0), color_hex="#9cc8e8", reach_m=32.0, target_irradiance=6.5, radius=2.5)
    b.add_point_light("upper_tube_fill", (px + 18.0, py + 32.0, -14.0), color_hex="#d4c6b4", reach_m=48.0, target_irradiance=5.0, radius=3.5)
    b.add_point_light("torch_ice_1", (px - 2.8, py + 54.0, -39.5), color_hex="#ff9d42", reach_m=22.0, target_irradiance=8.0, radius=0.4)
    b.add_point_light("torch_ice_2", (px + 2.8, py + 70.0, -39.5), color_hex="#ff9d42", reach_m=22.0, target_irradiance=8.0, radius=0.4)
    b.add_point_light("cold_trap_glow", (px, py + 78.0, -38.5), color_hex="#7cc5e6", reach_m=24.0, target_irradiance=4.5, radius=1.8)

    b.install_depth_mist_compositor(mist_hex="#1b2630", mist_strength=0.20, vignette=0.14, scene_radius=float(anc["radius_xy_m"]))

    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    v_ice = v_by_slug["vista_ice_chamber_eye"]
    pos_ice = list(v_ice["forma_bl"]["pos"])
    pos_ice[2] += float(v_ice["eye_height"])
    b.add_camera("vista_ice_chamber_eye", tuple(pos_ice), tuple(v_ice["forma_bl"]["target"]), lens=24.0)
    # Geological cross-section cutaway camera seeing sunlit LiDAR collapse crater + stacked subsurface tubes
    b.add_camera("vista_stacked_cutaway", (px + 86.0, py + 32.0, -4.0), (px, py + 44.0, -21.0), lens=26.0)

    doc = b.build_scene_dict("vista_stacked_cutaway", bg_hex="#18242e")
    scene_json = b.write_packed(doc, OUT_DIR, "skull_cave_vork")

    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[Skull vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [
        ("I. Skull Cave — 1.75m Eye-Level Permanent Ice Floor (-42m)", "0/1", "vista_ice_chamber_eye"),
        ("II. Skull Cave — Real OpenTopography LAZ Collapse + Stacked Tube", "0/1", "vista_stacked_cutaway"),
    ]
    strip = V.run_vork_probes(b, doc, probes, OUT_DIR, slug="skull_cave", profile="std/final", samples=48, cols=2)
    print(f"[Skull VORK Done] {strip} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
