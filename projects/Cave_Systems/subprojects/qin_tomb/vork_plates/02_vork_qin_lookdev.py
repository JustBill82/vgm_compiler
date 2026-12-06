"""Subproject 1 (Qin Tomb — Digong Underground Palace): VORK 0.6.3 Ray-Traced Lookdev.

Mounts `forma_src/digong_palace_interior.glb` driven strictly from `anchors.json`,
maps OpenPBR materials (`use_vcol=False`), places physical `reach_m` whale-oil
brazier point lights + mercury-vapor depth mist, preflights with `vork_check(..., shaders=True)`,
and renders 2 lookdev plates in one warm VORK session.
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
OUT_DIR = SUB_ROOT / "vork_plates"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors.json")

    b = V.VorkSceneBuilder(width=1280, height=720)

    # OpenPBR Qin Imperial Palette (use_vcol=False on all Forma GLBs!)
    b.mats.leather("v_loess", "#76614a", rough=0.90, coat=0.02, use_vcol=False)
    b.mats.leather("v_ashlar", "#4d5258", rough=0.80, coat=0.05, use_vcol=False)
    b.mats.leather("v_flagstone", "#282c31", rough=0.66, coat=0.10, use_vcol=False)
    b.mats.metal("v_bronze", "#7a663b", rough=0.34, metal=0.62, use_vcol=False)
    b.mats.leather("v_lacquer", "#681f18", rough=0.32, coat=0.38, use_vcol=False)
    b.mats.leather("v_jade", "#3f7a61", rough=0.22, coat=0.45, use_vcol=False)
    b.mats.metal("v_mercury", "#cfd9e2", rough=0.05, metal=0.62, use_vcol=False)
    b.mats.emissive("v_flame", "#ffae3d", luminance=28.0, rough=0.18)
    b.mats.emissive("v_pearl", "#fff3cf", luminance=16.0, rough=0.16)

    slot_map = {
        "qin_rammed_loess": "v_loess",
        "qin_ashlar_stone": "v_ashlar",
        "qin_dark_flagstone": "v_flagstone",
        "qin_cast_bronze": "v_bronze",
        "qin_imperial_lacquer": "v_lacquer",
        "qin_burial_jade": "v_jade",
        "qin_liquid_mercury": "v_mercury",
        "qin_whale_oil_flame": "v_flame",
        "qin_constellation_pearl": "v_pearl",
    }

    mod = anc["modules"]["digong_palace_interior"]
    F.mount_forma_in_vork(b, "digong_palace_interior", Path(mod["glb"]), materials=slot_map, loc_bl=tuple(mod["offset_forma"]))

    # Subterranean whale-oil illumination (physical reach_m) + cool cutaway ambient fill
    b.add_env_light("vault_amb", "#1b232b", energy=0.55)
    b.add_sun_light("cutaway_key", (-95.0, -110.0, 95.0), (-4.0, 0.0, 3.0), color_hex="#e6d3b8", energy=2.1, angle=0.06)

    # Physical inverse-square whale-oil braziers flanking the imperial sarcophagus & mercury sea
    for idx, (lx, ly) in enumerate([(-14.0, -6.2), (-14.0, 6.2), (6.0, -6.2), (6.0, 6.2), (22.0, 0.0)]):
        b.add_point_light(f"whale_oil_{idx}", (lx, ly, 3.3), color_hex="#ffab4c", reach_m=24.0, target_irradiance=6.5, radius=0.45)
    b.add_point_light("sarcophagus_accent", (-4.0, 0.0, 8.2), color_hex="#ffe1b5", reach_m=18.0, target_irradiance=7.0, radius=1.2)

    b.install_depth_mist_compositor(mist_hex="#151c22", mist_strength=0.28, vignette=0.14, scene_radius=float(anc["radius_xy_m"]))

    # Cameras from verified anchors.json vistas
    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    for slug, lens in (("vista_eye_sarcophagus", 26.0), ("vista_cutaway_overview", 28.0)):
        v = v_by_slug[slug]
        pos = list(v["forma_bl"]["pos"])
        pos[2] += float(v["eye_height"])
        tgt = list(v["forma_bl"]["target"])
        b.add_camera(slug, tuple(pos), tuple(tgt), lens=lens)

    doc = b.build_scene_dict("vista_cutaway_overview", bg_hex="#0f151b")
    scene_json = b.write_packed(doc, OUT_DIR, "qin_digong_vork")

    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[Qin vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [
        ("I. Qin Digong — 1.75m Eye-Level Sarcophagus & Mercury Channels", "0/1", "vista_eye_sarcophagus"),
        ("II. Qin Digong — 140x110m Palace & 80x50x15m Vault Cutaway", "0/1", "vista_cutaway_overview"),
    ]
    strip = V.run_vork_probes(b, doc, probes, OUT_DIR, slug="qin_digong", profile="std/final", samples=48, cols=2)
    print(f"[Qin VORK Done] {strip} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
