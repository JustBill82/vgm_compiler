"""Step 5 (Chavín de Huántar) — VORK 0.6+ OpenPBR Ray-Traced Blocking Verification Strip.

Mounts the co-registered strict-manifold Forma GLBs driven directly from `forma_src/anchors.json`:
  - Scene A (Explorable Master): `chavin_above_ground.glb` + `chavin_subterranean_galleries.glb`
      1. Monumental Center Aerial Overview (East -> West across Plaza Mayor, Black & White Portal, Circular Plaza, Buildings A–F)
      2. Sunken Circular Plaza (1.75 m observer looking West up the Principal Staircase to Building B & Oracle Duct)
      3. Black and White Portal (1.75 m observer on East Terrace facing the dual Black Limestone / White Granite columns & lintel)
      4. Lanzón Gallery Interior (1.58 m Formative Andean Priest eye height down the 12 m narrowing corridor -> 4.53 m Lanzón Monolith)
      5. Inner Lanzón Cruciform Sanctum Close-Up (warm ritual torchlight + sculpted 4.53 m lanceolate granite monolith)
  - Scene B (Architectural Cutaway): `chavin_master_cutaway.glb`
      6. Full Above-Ground + Subterranean Cutaway (exposing Lanzón, 3-channel oracle ducts, Laberintos, Doble Ménsula,
         Columnas-Vigas, Ofrendas, Caracolas, and Rocas drainage canals inside the monumental shells)

Preflights with `vork_check(..., shaders=True)` + `audit_roughness_contrast(..., min_delta_r=0.55)`,
renders all 6 ray-traced OpenPBR panels, and stitches `vork_plates/chavin_blocking.probe.strip.png`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F
import vgm_core.vork_engine as V

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "chavin_de_huantar"
FORMA_DIR = SUB_ROOT / "forma_src"
OUT_DIR = SUB_ROOT / "vork_plates"


def build_chavin_materials(b: V.VorkSceneBuilder) -> dict[str, str]:
    """OpenPBR Chavín stone, granite, limestone, water & torch palette (use_vcol=False on all Forma GLBs)."""
    b.mats.leather("v_ashlar_warm", "#807563", rough=0.86, coat=0.02, use_vcol=False)
    b.mats.leather("v_ashlar_dark", "#544f48", rough=0.88, coat=0.02, use_vcol=False)
    b.mats.leather("v_white_granite", "#ccc5b8", rough=0.70, coat=0.06, use_vcol=False)
    b.mats.leather("v_black_limestone", "#2a2e33", rough=0.52, coat=0.14, use_vcol=False)
    b.mats.leather("v_plaza_sandstone", "#b4a383", rough=0.82, coat=0.02, use_vcol=False)
    b.mats.leather("v_gallery_stone", "#635d54", rough=0.86, coat=0.03, use_vcol=False)
    b.mats.leather("v_gallery_floor", "#49453e", rough=0.84, coat=0.04, use_vcol=False)
    b.mats.leather("v_lanzon_granite", "#dcd4c3", rough=0.58, coat=0.10, use_vcol=False)
    b.mats.leather("v_duct_stone", "#3b3834", rough=0.82, coat=0.03, use_vcol=False)
    b.mats.metal("v_canal_water", "#2b5d6c", rough=0.05, metal=0.12, use_vcol=False)
    b.mats.leather("v_valley_earth", "#5f5844", rough=0.94, coat=0.01, use_vcol=False)
    b.mats.emissive("v_torch_flame", "#ff9e38", luminance=7.0, rough=0.18)

    return {
        "chavin_ashlar_warm": "v_ashlar_warm",
        "chavin_ashlar_dark": "v_ashlar_dark",
        "chavin_white_granite": "v_white_granite",
        "chavin_black_limestone": "v_black_limestone",
        "chavin_plaza_sandstone": "v_plaza_sandstone",
        "chavin_gallery_stone": "v_gallery_stone",
        "chavin_gallery_floor": "v_gallery_floor",
        "chavin_lanzon_granite": "v_lanzon_granite",
        "chavin_duct_stone": "v_duct_stone",
        "chavin_canal_water": "v_canal_water",
        "chavin_valley_earth": "v_valley_earth",
        "chavin_torch_flame": "v_torch_flame",
    }


def add_chavin_lighting(b: V.VorkSceneBuilder) -> None:
    """High-altitude Andean crisp morning sun (+X/+Y -> Building A/B east facades!) + warm subterranean torch bounce."""
    # High-altitude 3,180 m Andean crisp sky ambient + raking morning sun illuminating east portals & Circular Plaza!
    b.add_env_light("andean_sky", "#7aa0c4", energy=0.55)
    b.add_sun_light("andean_morning_sun", (240.0, 95.0, 145.0), (45.0, -35.0, 10.0), color_hex="#fff0d6", energy=4.2, angle=0.025)

    # Subterranean Lanzón Gallery physical inverse-square warm resin-torch lights (balanced chiaroscuro on pale granite!)
    b.add_point_light("torch_lanzon_s", (1.35, -0.38, 14.3), color_hex="#ffa240", reach_m=5.0, target_irradiance=1.7, radius=0.09)
    b.add_point_light("torch_lanzon_n", (1.35, 0.38, 14.3), color_hex="#ffa240", reach_m=5.0, target_irradiance=1.7, radius=0.09)
    b.add_point_light("torch_lanzon_up", (0.85, 0.0, 15.9), color_hex="#ffd294", reach_m=4.0, target_irradiance=1.2, radius=0.14)
    b.add_point_light("torch_corr_mid", (6.5, 0.0, 15.15), color_hex="#ff9a36", reach_m=6.0, target_irradiance=1.4, radius=0.10)
    b.add_point_light("torch_corr_east", (12.2, 0.0, 15.20), color_hex="#ff9a36", reach_m=6.0, target_irradiance=1.2, radius=0.10)
    b.add_point_light("torch_cross_s", (13.6, -2.5, 15.30), color_hex="#ffa03c", reach_m=5.5, target_irradiance=1.3, radius=0.10)
    b.add_point_light("torch_cross_n", (13.6, 2.5, 15.30), color_hex="#ffa03c", reach_m=5.5, target_irradiance=1.3, radius=0.10)


def add_vista_cam(b: V.VorkSceneBuilder, v_by_slug: dict[str, dict], slug: str, lens: float) -> None:
    v = v_by_slug[slug]
    pos = list(v["forma_bl"]["pos"])
    pos[2] += float(v["eye_height"])
    tgt = list(v["forma_bl"]["target"])
    b.add_camera(slug, tuple(pos), tuple(tgt), lens=lens)


def render_scene_panels(
    scene_name: str,
    glb_names: list[str],
    cameras: list[tuple[str, str, float]],
    anc: dict,
    samples: int = 48,
) -> list[tuple[str, Path]]:
    b = V.VorkSceneBuilder(width=1280, height=720)
    slot_map = build_chavin_materials(b)
    for mod_name in glb_names:
        mod = anc["modules"][mod_name]
        glb_p = Path(mod["glb"])
        glb_slots = set(F.inspect_glb_materials(glb_p))
        mod_map = {k: v for k, v in slot_map.items() if k in glb_slots}
        F.mount_forma_in_vork(b, mod_name, glb_p, materials=mod_map, loc_bl=tuple(mod["offset_forma"]))
    add_chavin_lighting(b)
    b.install_depth_mist_compositor(mist_hex="#9cb3c9", mist_strength=0.14, vignette=0.10, scene_radius=210.0)

    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    for slug, _, lens in cameras:
        add_vista_cam(b, v_by_slug, slug, lens)

    doc = b.build_scene_dict(cameras[0][0], bg_hex="#7d9ec0")
    # Audit roughness contrast (dry masonry >= 0.82 vs canal water 0.05 -> delta_r >= 0.77 >= 0.55)
    rc = b.mats.audit_roughness_contrast(
        ["v_ashlar_warm", "v_plaza_sandstone", "v_gallery_floor"],
        ["v_canal_water"],
        min_delta_r=0.55,
    )
    print(f"[{scene_name} roughness audit] ok={rc.get('ok')} delta_r={rc.get('delta_r')}")
    assert rc.get("ok", True), rc
    sub_out = OUT_DIR / scene_name
    sub_out.mkdir(parents=True, exist_ok=True)
    scene_json = b.write_packed(doc, sub_out, scene_name)
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[{scene_name} vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [(label, "0/1", slug) for slug, label, _ in cameras]
    V.run_vork_probes(b, doc, probes, sub_out, slug=scene_name, profile="std/final", samples=samples, cols=min(3, len(probes)))
    import json
    man = json.loads((sub_out / f"{scene_name}.probe.manifest.json").read_text(encoding="utf-8"))
    return [(t["label"], Path(t["path"])) for t in man["tiles"]]


def stitch_contact_strip(panels: list[tuple[str, Path]], out_png: Path, cols: int = 3) -> None:
    tw, th = 640, 360
    bar_h = 34
    rows = (len(panels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + bar_h)), (16, 19, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, path) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * (th + bar_h)
        im = Image.open(path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + bar_h))
        draw.rectangle([x0, y0, x0 + tw, y0 + bar_h], fill=(24, 29, 36))
        draw.text((x0 + 12, y0 + 10), label, fill=(235, 240, 248))
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + th + bar_h - 1], outline=(70, 82, 98), width=1)
    canvas.save(out_png)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors.json")

    panels_a = render_scene_panels(
        "chavin_explorable_vork",
        ["chavin_above_ground", "chavin_subterranean_galleries"],
        [
            ("vista_site_aerial_east", "I. Chavin Monumental Center — Full Above-Ground Aerial", 28.0),
            ("vista_circular_plaza_west", "II. Circular Plaza (21 m) -> Principal Stair & Oracle Duct", 24.0),
            ("vista_black_white_portal", "III. Building A — Black and White Portal (Limestone and Granite)", 28.0),
            ("vista_lanzon_corridor_interior", "IV. Subterranean Lanzon Corridor (1.58m Priest Eye Height)", 22.0),
            ("vista_lanzon_sanctum_closeup", "V. Inner Cruciform Sanctum — 4.53m Granite Lanzon Monolith", 20.0),
        ],
        anc,
        samples=48,
    )
    panels_b = render_scene_panels(
        "chavin_cutaway_vork",
        ["chavin_master_cutaway"],
        [
            ("vista_cutaway_labyrinth", "VI. Architectural Cutaway — Exposed Subterranean Labyrinth", 26.0),
        ],
        anc,
        samples=48,
    )

    strip_png = OUT_DIR / "chavin_blocking.probe.strip.png"
    stitch_contact_strip(panels_a + panels_b, strip_png, cols=3)
    print(f"[Chavin VORK Blocking Strip] Saved {strip_png} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
