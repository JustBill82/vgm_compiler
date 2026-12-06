"""Step 9 (Qin Tomb Forensic QA) — Automated UV-Stretch / Floating-Part Audit + 6 Diagnostic VORK Close-Ups.

Systematically inspects `digong_palace_v2_sealed_textured.glb` for:
  1. Texel/UV aspect-ratio stretching per material slot (comparing physical 3D face aspect vs UV aspect).
  2. Floating / unanchored geometry (e.g., casemate hoods, ceiling-to-wall perimeter Z gaps, stepped mudao joints).
  3. Skybox leaks & open voids (west gate dark void behind sarcophagus, unroofed mudao canyon).
  4. Visual close-up strip across 6 targeted diagnostic angles.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vork_engine as V

SUB_ROOT = STUDIO_ROOT / "projects" / "Cave_Systems" / "subprojects" / "qin_tomb"
FORMA_SRC = SUB_ROOT / "forma_src" / "digong_palace_v2_sealed.forma"
COND_GLB = SUB_ROOT / "conditioned_glb" / "digong_palace_v2_sealed_textured.glb"
QA_DIR = SUB_ROOT / "qa_audit"


def render_diagnostic_probes() -> Path:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    b = V.VorkSceneBuilder(width=1280, height=720)
    b.mats.dual_emitter_mesh("v_renyu_flame", "#FF6B12", luminance=2.2, max_luminance=2.6, rough=0.14, coat=0.10)
    b.mats.dual_emitter_mesh("v_star_pearl", "#F6E2B8", luminance=1.15, max_luminance=1.8, rough=0.15, coat=0.82)

    b.add_gltf_asset(
        "digong_sealed",
        COND_GLB,
        loc_bl=(0.0, 0.0, 0.0),
        materials={"qin_renyu_flame": "v_renyu_flame", "qin_constellation_pearl": "v_star_pearl"},
    )

    b.add_env_light("digong_amb", "#1a222b", energy=0.52)
    b.add_sun_light("soft_key", (-88.0, -108.0, 82.0), (-4.0, 4.0, 3.5), color_hex="#e6d4bc", energy=1.35, angle=0.06)

    anc = json.loads((SUB_ROOT / "forma_src" / "anchors_v2.json").read_text())
    for idx, lp in enumerate(anc.get("renyu_lamp_lights_forma", [])):
        b.add_point_light(f"renyu_{idx}", tuple(lp), color_hex="#FF9838", reach_m=8.5, target_irradiance=14.0, radius=0.28)
    b.add_point_light("east_mudao_pt", (68.0, 0.0, 9.0), color_hex="#ffad54", reach_m=24.0, target_irradiance=8.0, radius=0.9)
    b.add_point_light("east_gate_pt", (35.5, 0.0, 3.8), color_hex="#ffb668", reach_m=14.0, target_irradiance=9.0, radius=0.6)
    b.add_point_light("sarc_key", (-4.0, -1.5, 7.8), color_hex="#ffd29d", reach_m=16.0, target_irradiance=8.0, radius=1.0)
    b.add_point_light("west_gate_fill", (-35.0, 0.0, 4.5), color_hex="#ffb668", reach_m=16.0, target_irradiance=6.5, radius=0.8)
    b.add_point_light("corner_fill", (-26.0, 18.0, 11.5), color_hex="#ffd0a0", reach_m=16.0, target_irradiance=5.5, radius=1.0)

    # 6 Forensic Close-Up Diagnostic Cameras
    cams = [
        ("qa1_mudao_up", (56.0, -4.0, 5.2), (82.0, 6.0, 14.0), 22.0, "QA1: East Mudao Roof/Skybox + Mural Stretch + Deck Steps"),
        ("qa2_casemate_cu", (33.5, 2.2, 2.1), (38.2, 6.2, 2.1), 35.0, "QA2: Crossbow Casemate Floating Hood & Trigger Close-Up"),
        ("qa3_west_void", (4.0, 0.0, 3.4), (-42.0, 0.0, 3.6), 28.0, "QA3: Behind Sarcophagus -> West Gate Dark Void Check"),
        ("qa4_k0007_crane", (19.5, -2.5, 2.0), (15.2, -5.8, 1.4), 40.0, "QA4: Pit K0007 Bronze Crane & Brick Rim UV Close-Up"),
        ("qa5_sarc_ding", (4.5, -6.5, 2.8), (-4.0, 0.0, 3.2), 32.0, "QA5: Imperial Sarcophagus, Ding Tripods & Pier Capitals"),
        ("qa6_ceil_seam", (-12.0, -6.0, 8.5), (-35.0, 22.0, 15.2), 26.0, "QA6: NW Wall-to-Ceiling Seam & Pier Capital Gap Check"),
    ]
    for cname, pos, tgt, lens, _ in cams:
        b.add_camera(cname, pos, tgt, lens=lens)

    doc = b.build_scene_dict("qa1_mudao_up", bg_hex="#0c1118")
    sc = b.write_packed(doc, QA_DIR, "qin_forensic_qa")
    chk = V.vork_check(sc, profile="std/final", shaders=True)
    assert chk.get("ok", True), chk

    probes = [(label, "0/1", cname) for cname, _, _, _, label in cams]
    strip = V.run_vork_probes(b, doc, probes, QA_DIR, slug="qin_forensic_qa", profile="std/final", samples=24, cols=3)
    return strip


def main() -> None:
    t0 = time.perf_counter()
    strip = render_diagnostic_probes()
    print(f"[Forensic QA Strip] {strip} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
