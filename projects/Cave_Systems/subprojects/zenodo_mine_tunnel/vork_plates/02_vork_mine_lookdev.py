"""Subproject 2 (Zenodo 18835599 Mine Tunnel): VORK 0.6.3 Ray-Traced Lookdev.

Mounts the Blender-conditioned real LiDAR STL (`conditioned_glb/mine_tunnel_game.glb`)
together with the strict-manifold Forma steel rails & UWB survey beacons
(`forma_src/mine_tunnel_forma_props.glb`), validates with `vork_check(..., shaders=True)`,
and renders interior bore + exterior shell plates in one warm VORK session.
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

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "zenodo_mine_tunnel"
FORMA_DIR = SUB_ROOT / "forma_src"
COND_DIR = SUB_ROOT / "conditioned_glb"
OUT_DIR = SUB_ROOT / "vork_plates"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors.json")

    b = V.VorkSceneBuilder(width=1280, height=720)
    b.mats.leather("v_mine_rock", "#544e48", rough=0.88, coat=0.06, use_vcol=False)
    b.mats.metal("v_steel_rail", "#565d64", rough=0.38, metal=0.60, use_vcol=False)
    b.mats.leather("v_oak_tie", "#5a422b", rough=0.86, coat=0.02, use_vcol=False)
    b.mats.emissive("v_beacon", "#ffaa3d", luminance=26.0, rough=0.16)

    F.mount_forma_in_vork(
        b, "mine_tunnel_scan", COND_DIR / "mine_tunnel_game.glb",
        materials={"DefaultMaterial": "v_mine_rock"}, loc_bl=(0.0, 0.0, 0.0),
    )
    F.mount_forma_in_vork(
        b, "mine_forma_props", FORMA_DIR / "mine_tunnel_forma_props.glb",
        materials={"mine_steel_rail": "v_steel_rail", "mine_oak_tie": "v_oak_tie", "mine_survey_beacon": "v_beacon"},
        loc_bl=(0.0, 0.0, 0.0),
    )

    b.add_env_light("mine_env", "#1a2028", energy=0.50)
    b.add_sun_light("ext_key", (-70.0, -90.0, 65.0), (0.0, 0.0, 4.0), color_hex="#dce4ee", energy=2.4, angle=0.05)

    # Interior survey beacon lights placed dead-center inside the measured straight drift (x=0..26)
    for idx, (lx, ly, lz) in enumerate([
        (4.0, -7.8, 5.35),
        (11.0, -6.9, 5.30),
        (18.0, -6.0, 5.25),
        (25.0, -4.9, 5.10),
        (-16.0, -3.5, 5.20),
    ]):
        b.add_point_light(f"uwb_light_{idx}", (lx, ly, lz), color_hex="#ffba66", reach_m=18.0, target_irradiance=7.5, radius=0.25)

    b.install_depth_mist_compositor(mist_hex="#14181e", mist_strength=0.18, vignette=0.14, scene_radius=float(anc["radius_xy_m"]))

    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    # Dead-center straight drift camera inside real excavated gallery (floor z~3.85, ceiling z~6.15)
    b.add_camera("vista_interior_bore", (0.5, -8.30, 5.05), (24.0, -5.00, 4.85), lens=22.0)
    v_ext = v_by_slug["vista_exterior_cutaway"]
    pos_ext = list(v_ext["forma_bl"]["pos"])
    pos_ext[2] += float(v_ext["eye_height"])
    b.add_camera("vista_exterior_cutaway", tuple(pos_ext), tuple(v_ext["forma_bl"]["target"]), lens=28.0)

    doc = b.build_scene_dict("vista_exterior_cutaway", bg_hex="#10151b")
    scene_json = b.write_packed(doc, OUT_DIR, "mine_tunnel_vork")

    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[Mine vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [
        ("I. Zenodo 18835599 — Interior Real-LiDAR Bore + Forma Rails", "0/1", "vista_interior_bore"),
        ("II. Zenodo 18835599 — 97m Excavated Mine Tunnel Shell Overview", "0/1", "vista_exterior_cutaway"),
    ]
    strip = V.run_vork_probes(b, doc, probes, OUT_DIR, slug="mine_tunnel", profile="std/final", samples=48, cols=2)
    print(f"[Mine VORK Done] {strip} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
