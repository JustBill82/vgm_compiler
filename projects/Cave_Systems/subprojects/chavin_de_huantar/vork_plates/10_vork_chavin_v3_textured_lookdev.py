"""Step 3d (Chavín de Huántar V3) — VORK 0.6+ Textured OpenPBR & Real-Horizon Archaeoastronomy Lookdev.

Mounts our Blender 5.3 conditioned, UV-verified (`violations=0`), BVH Cavity-AO + 1024x1024 PBR-textured
Chavín V3 GLBs AND the watertight 35 km Conchucos + Cordillera Blanca horizon ring (`chavin_conchucos_horizon_ring.glb`)
aligned to our locked WGS84 True North (`Az_can_X = 100.69 deg`):

  Strip 1 (`chavin_v3_textured_hero.probe.strip.png`, 6 panels @ 48 spp `std/final` OIDN):
    1. Monumental Center Aerial Overview (stratified ashlar + real Conchucos skyline ring!)
    2. Sunken Circular Plaza & Carved Champlevé Orthostats + Principal Staircase
    3. Black & White Portal Close-Up (flush tucked Upper Portada + White Granite vs Black Limestone split!)
    4. Lanzón Narrowing Corridor (damp acoustic masonry + dual-emitter resin torches)
    5. Lanzón Monolith Hero Close-Up (4.53 m carved white granite + raking 0 deg Oracle Duct grazing beam!)
    6. Master Architectural Cutaway (textured above + below ground!)

  Strip 2 (`chavin_v3_archaeoastronomy_lighting.probe.strip.png`, 4 panels @ 48 spp `std/final` OIDN):
    1. 900 BCE Solar Zenith Sunrise (Az=97.00 deg, clearing 19.37 deg Conchucos notch -> Circular Plaza & Bldg B)
    2. 900 BCE Southern Minor Lunar Standstill Moonrise (Az=106.50 deg, clearing 20.18 deg crest -> +1.31 deg Plaza Mayor lock!)
    3. 900 BCE December Solstice Dawn (Az=112.00 deg, clearing 21.14 deg crest -> oblique sweep across B&W Portal)
    4. Lanzón Sanctum 0 deg Mirror-Relayed Grazing Duct Beam (total darkness + narrow grazing spotlight popping 2-4 mm relief!)
"""
from __future__ import annotations

import json
import math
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
COND_DIR = SUB_ROOT / "conditioned_glb"
OUT_DIR = SUB_ROOT / "vork_plates"
ASTRO_JSON = SUB_ROOT / "blueprints" / "chavin_archaeoastronomy_kernel.json"

ABOVE_GLB = COND_DIR / "chavin_v3_above_ground_textured.glb"
SUB_GLB = COND_DIR / "chavin_v3_subterranean_textured.glb"
CUT_GLB = COND_DIR / "chavin_v3_cutaway_textured.glb"
HORIZON_GLB = FORMA_DIR / "chavin_conchucos_horizon_ring.glb"


def astro_sun_pos_bl(
    az_true_deg: float,
    alt_deg: float,
    tiein: dict,
    *,
    center_bl: tuple[float, float, float] = (44.12, 0.0, 7.95),
    dist_m: float = 3500.0,
) -> tuple[float, float, float]:
    """Convert true geographic (Az_true, altitude) into canonical Chavín `(X, Y, Z)` light source position."""
    tn_x, tn_y = tiein["canonical_true_north_unit_xy"]
    te_x, te_y = tiein["canonical_true_east_unit_xy"]
    az_r = math.radians(az_true_deg)
    alt_r = math.radians(alt_deg)
    hx = math.cos(az_r) * tn_x + math.sin(az_r) * te_x
    hy = math.cos(az_r) * tn_y + math.sin(az_r) * te_y
    ch = math.cos(alt_r)
    return (
        center_bl[0] + dist_m * ch * hx,
        center_bl[1] + dist_m * ch * hy,
        center_bl[2] + dist_m * math.sin(alt_r),
    )


def mount_conchucos_horizon(b: V.VorkSceneBuilder, tint_hex: str = "#5b665d") -> None:
    """Mount the real 35 km Copernicus GLO-30 Conchucos + Cordillera Blanca skyline ring."""
    b.mats.leather("v_conchucos_ridge", tint_hex, rough=0.96, coat=0.0, use_vcol=False)
    b.add_gltf_asset(
        "conchucos_35km_horizon_ring",
        HORIZON_GLB,
        loc_bl=(0.0, 0.0, 0.0),
        materials={"chavin_conchucos_ridge": "v_conchucos_ridge"},
    )


def add_subterranean_torches(b: V.VorkSceneBuilder, *, grazing_duct_beam: bool = True) -> None:
    """Physical inverse-square warm resin-torch lights + optional raking 0 deg grazing Oracle Duct beam onto Lanzón."""
    if grazing_duct_beam:
        # Narrow grazing beam emerging from the 12x8.5 cm central Oracle Duct at (14.5..1.5, 0.0, 14.95) raking the Lanzón's east face!
        b.add_point_light("oracle_duct_grazing_raker", (1.28, -0.34, 15.05), color_hex="#fff0d4", reach_m=3.6, target_irradiance=2.6, radius=0.05)
        b.add_point_light("torch_lanzon_s", (1.55, -0.45, 14.05), color_hex="#ff9a34", reach_m=4.6, target_irradiance=1.3, radius=0.08)
        b.add_point_light("torch_lanzon_n", (1.55, 0.45, 14.05), color_hex="#ff9a34", reach_m=4.6, target_irradiance=0.75, radius=0.08)
    else:
        b.add_point_light("torch_lanzon_s", (1.45, -0.42, 14.25), color_hex="#ffa03c", reach_m=5.0, target_irradiance=1.6, radius=0.09)
        b.add_point_light("torch_lanzon_n", (1.45, 0.42, 14.25), color_hex="#ffa03c", reach_m=5.0, target_irradiance=1.6, radius=0.09)
    b.add_point_light("torch_corr_mid", (6.5, 0.0, 15.15), color_hex="#ff9a36", reach_m=6.0, target_irradiance=1.35, radius=0.10)
    b.add_point_light("torch_corr_east", (12.2, 0.0, 15.20), color_hex="#ff9a36", reach_m=6.0, target_irradiance=1.15, radius=0.10)
    b.add_point_light("torch_cross_s", (13.6, -2.5, 15.30), color_hex="#ffa03c", reach_m=5.5, target_irradiance=1.2, radius=0.10)
    b.add_point_light("torch_cross_n", (13.6, 2.5, 15.30), color_hex="#ffa03c", reach_m=5.5, target_irradiance=1.2, radius=0.10)


def add_vista_cam(b: V.VorkSceneBuilder, v_by_slug: dict[str, dict], slug: str, lens: float, clip_end: float = 8000.0) -> None:
    v = v_by_slug[slug]
    pos = list(v["forma_bl"]["pos"])
    pos[2] += float(v["eye_height"])
    tgt = list(v["forma_bl"]["target"])
    b.add_camera(slug, tuple(pos), tuple(tgt), lens=lens, clip_end=clip_end)


def render_vork_batch(
    scene_name: str,
    b: V.VorkSceneBuilder,
    cameras: list[tuple[str, str]],
    bg_hex: str,
    *,
    samples: int = 48,
    audit_glb: Path | None = None,
) -> list[tuple[str, Path]]:
    if audit_glb is not None:
        rc = b.mats.audit_roughness_contrast(
            ["chavin_gallery_stone", "chavin_gallery_floor"],
            ["chavin_canal_water"],
            min_delta_r=0.55,
            min_walking_r=0.75,
            max_liquid_r=0.06,
            glb_path=audit_glb,
        )
        print(f"[{scene_name} GLB Roughness Contrast] ok={rc['ok']} delta_r={rc['delta_r']:.3f}")
        assert rc["ok"], rc

    doc = b.build_scene_dict(cameras[0][0], bg_hex=bg_hex)
    sub_out = OUT_DIR / scene_name
    sub_out.mkdir(parents=True, exist_ok=True)
    scene_json = b.write_packed(doc, sub_out, scene_name)
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[{scene_name} vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [(label, "0/1", slug) for slug, label in cameras]
    V.run_vork_probes(b, doc, probes, sub_out, slug=scene_name, profile="std/final", samples=samples, cols=min(3, len(probes)))
    man = json.loads((sub_out / f"{scene_name}.probe.manifest.json").read_text(encoding="utf-8"))
    return [(t["label"], Path(t["path"])) for t in man["tiles"]]


def stitch_strip(panels: list[tuple[str, Path]], out_png: Path, cols: int = 3) -> None:
    tw, th = 640, 360
    bar_h = 34
    rows = (len(panels) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + bar_h)), (14, 17, 22))
    dr = ImageDraw.Draw(canvas)
    for idx, (label, path) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * (th + bar_h)
        im = Image.open(path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + bar_h))
        dr.rectangle([x0, y0, x0 + tw, y0 + bar_h], fill=(22, 26, 34))
        dr.text((x0 + 12, y0 + 10), label, fill=(238, 242, 248))
        dr.rectangle([x0, y0, x0 + tw - 1, y0 + th + bar_h - 1], outline=(72, 84, 100), width=1)
    canvas.save(out_png)
    print(f"[Saved Strip] -> {out_png}")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors_v2.json")
    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    astro = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    tiein = astro["wgs84_ortho_tiein"]

    # =========================================================================
    # STRIP 1: 6-PANEL V3 TEXTURED HERO & SUBTERRANEAN LOOKDEV
    # =========================================================================
    b_hero = V.VorkSceneBuilder(width=1280, height=720)
    b_hero.add_gltf_asset("chavin_v3_above", ABOVE_GLB, loc_bl=(0.0, 0.0, 0.0))
    b_hero.add_gltf_asset("chavin_v3_sub", SUB_GLB, loc_bl=(0.0, 0.0, 0.0))
    mount_conchucos_horizon(b_hero, tint_hex="#556157")

    # Crisp 3,165 m Andean mid-morning sun clearing the Conchucos ridge (Az=97 deg Solar Zenith, alt=34 deg)
    sun_morn = astro_sun_pos_bl(97.0, 34.0, tiein)
    b_hero.add_env_light("andean_sky", "#7ba4cc", energy=0.52)
    b_hero.add_sun_light("andean_morning_sun", sun_morn, (45.0, -35.0, 10.0), color_hex="#fff0d8", energy=4.4, angle=0.022)
    add_subterranean_torches(b_hero, grazing_duct_beam=True)
    b_hero.install_depth_mist_compositor(mist_hex="#9cb5ce", mist_strength=0.14, vignette=0.10, scene_radius=1200.0)

    add_vista_cam(b_hero, v_by_slug, "vista_site_aerial_east", 30.0)
    add_vista_cam(b_hero, v_by_slug, "vista_circular_plaza_west", 28.0)
    add_vista_cam(b_hero, v_by_slug, "vista_black_white_portal", 34.0)
    add_vista_cam(b_hero, v_by_slug, "vista_lanzon_corridor_interior", 24.0)
    add_vista_cam(b_hero, v_by_slug, "vista_lanzon_sanctum_closeup", 32.0)

    p_hero = render_vork_batch(
        "chavin_v3_hero_explorable",
        b_hero,
        [
            ("vista_site_aerial_east", "I. V3 Aerial + 35km Conchucos Horizon Ring"),
            ("vista_circular_plaza_west", "II. Circular Plaza Carved Champleve Orthostats"),
            ("vista_black_white_portal", "III. B&W Portal (Flush Tuck + White/Black Split)"),
            ("vista_lanzon_corridor_interior", "IV. Lanzon Narrowing Corridor (Damp Ashlar)"),
            ("vista_lanzon_sanctum_closeup", "V. Lanzon Monolith (Grazing 0 deg Duct Light)"),
        ],
        bg_hex="#7d9fc2",
        samples=48,
        audit_glb=SUB_GLB,
    )

    # Panel VI: Cutaway textured master
    b_cut = V.VorkSceneBuilder(width=1280, height=720)
    b_cut.add_gltf_asset("chavin_v3_cutaway", CUT_GLB, loc_bl=(0.0, 0.0, 0.0))
    mount_conchucos_horizon(b_cut, tint_hex="#556157")
    b_cut.add_env_light("andean_sky", "#7ba4cc", energy=0.58)
    b_cut.add_sun_light("andean_morning_sun", sun_morn, (45.0, -35.0, 10.0), color_hex="#fff0d8", energy=4.0, angle=0.025)
    add_subterranean_torches(b_cut, grazing_duct_beam=False)
    b_cut.install_depth_mist_compositor(mist_hex="#9cb5ce", mist_strength=0.12, vignette=0.10, scene_radius=1200.0)
    add_vista_cam(b_cut, v_by_slug, "vista_cutaway_labyrinth", 32.0)

    p_cut = render_vork_batch(
        "chavin_v3_hero_cutaway",
        b_cut,
        [("vista_cutaway_labyrinth", "VI. V3 Textured Master Cutaway (Above + Below)")],
        bg_hex="#7d9fc2",
        samples=48,
    )
    stitch_strip(p_hero + p_cut, OUT_DIR / "chavin_v3_textured_hero.probe.strip.png", cols=3)

    # =========================================================================
    # STRIP 2: 4-PANEL 900 BCE REAL-HORIZON ARCHAEOASTRONOMY LIGHTING PROOF
    # =========================================================================
    astro_panels: list[tuple[str, Path]] = []

    # 2A. 900 BCE Solar Zenith Sunrise breaking the 19.37 deg Conchucos notch (Az=97.00 deg, alt=20.6 deg -> real valley ridge shadow!)
    b_zen = V.VorkSceneBuilder(width=1280, height=720)
    b_zen.add_gltf_asset("chavin_v3_above", ABOVE_GLB, loc_bl=(0.0, 0.0, 0.0))
    mount_conchucos_horizon(b_zen, tint_hex="#4e524a")
    b_zen.add_env_light("dawn_sky", "#c8966e", energy=0.38)
    b_zen.add_sun_light("zenith_dawn", astro_sun_pos_bl(97.00, 20.8, tiein), (44.12, 0.0, 8.5), color_hex="#ffc47d", energy=5.6, angle=0.014)
    b_zen.install_depth_mist_compositor(mist_hex="#cfa683", mist_strength=0.18, vignette=0.12, scene_radius=1200.0)
    b_zen.add_camera("cam_zenith_cp", (59.5, -18.5, 16.5), (24.0, 0.0, 12.0), lens=26.0, clip_end=8000.0)
    astro_panels += render_vork_batch(
        "chavin_v3_astro_zenith",
        b_zen,
        [("cam_zenith_cp", "1. 900 BCE Solar Zenith Dawn (Az 97.0, 19.4 deg Crest)")],
        bg_hex="#cf9c74",
        samples=48,
    )

    # 2B. 900 BCE Southern Minor Lunar Standstill Full Moonrise (Az=106.50 deg, crest 20.18 deg -> +1.31 deg Plaza Mayor Lock!)
    b_moon = V.VorkSceneBuilder(width=1280, height=720)
    b_moon.add_gltf_asset("chavin_v3_above", ABOVE_GLB, loc_bl=(0.0, 0.0, 0.0))
    b_moon.add_gltf_asset("chavin_v3_sub", SUB_GLB, loc_bl=(0.0, 0.0, 0.0))
    mount_conchucos_horizon(b_moon, tint_hex="#18202c")
    b_moon.add_env_light("andean_night", "#203452", energy=0.22)
    b_moon.add_sun_light("minor_standstill_moon", astro_sun_pos_bl(106.50, 21.6, tiein), (108.0, -60.0, 4.0), color_hex="#a8ccff", energy=2.3, angle=0.016)
    # Warm ritual hearth glow spilling from the Black & White Portal porch under silver moonlight!
    b_moon.add_point_light("portal_hearth_n", (60.6, -59.0, 10.6), color_hex="#ff9a36", reach_m=14.0, target_irradiance=1.8, radius=0.25)
    b_moon.add_point_light("portal_hearth_s", (60.6, -61.8, 10.6), color_hex="#ff9a36", reach_m=14.0, target_irradiance=1.8, radius=0.25)
    b_moon.install_depth_mist_compositor(mist_hex="#1c2c44", mist_strength=0.22, vignette=0.14, scene_radius=1200.0)
    b_moon.add_camera("cam_moon_pm", (192.0, -82.0, 22.0), (74.0, -60.0, 8.5), lens=26.0, clip_end=8000.0)
    astro_panels += render_vork_batch(
        "chavin_v3_astro_moon",
        b_moon,
        [("cam_moon_pm", "2. 900 BCE S.Minor Lunar Standstill (Az 106.5 -> Plaza Mayor)")],
        bg_hex="#132036",
        samples=48,
    )

    # 2C. 900 BCE December Solstice Dawn (Az=112.00 deg, crest 21.14 deg -> Oblique sweep across B&W Portal)
    b_sol = V.VorkSceneBuilder(width=1280, height=720)
    b_sol.add_gltf_asset("chavin_v3_above", ABOVE_GLB, loc_bl=(0.0, 0.0, 0.0))
    mount_conchucos_horizon(b_sol, tint_hex="#544d44")
    b_sol.add_env_light("solstice_sky", "#c99a74", energy=0.35)
    b_sol.add_sun_light("dec_solstice_dawn", astro_sun_pos_bl(112.00, 22.5, tiein), (60.6, -60.4, 10.5), color_hex="#ffbe6e", energy=5.8, angle=0.014)
    b_sol.install_depth_mist_compositor(mist_hex="#cca27e", mist_strength=0.16, vignette=0.12, scene_radius=1200.0)
    b_sol.add_camera("cam_sol_portal", (84.0, -48.0, 14.5), (56.0, -61.5, 11.5), lens=32.0, clip_end=8000.0)
    astro_panels += render_vork_batch(
        "chavin_v3_astro_solstice",
        b_sol,
        [("cam_sol_portal", "3. 900 BCE Dec Solstice Dawn (Az 112.0, 21.1 deg Crest)")],
        bg_hex="#ce9970",
        samples=48,
    )

    # 2D. Lanzón Monolith in TOTAL DARKNESS lit ONLY by a raking 0 deg mirror-relayed beam from the 12x8.5 cm Oracle Duct!
    b_lz = V.VorkSceneBuilder(width=1280, height=720)
    b_lz.add_gltf_asset("chavin_v3_sub", SUB_GLB, loc_bl=(0.0, 0.0, 0.0))
    b_lz.add_env_light("cave_dark", "#040508", energy=0.01)
    # Focused narrow grazing raker representing mirror-relayed sunbeam emerging at 0 deg from east Oracle Duct!
    b_lz.add_point_light("duct_grazing_shaft", (1.26, -0.32, 15.02), color_hex="#ffe9c2", reach_m=3.2, target_irradiance=3.4, radius=0.04)
    b_lz.add_point_light("duct_bounce_subtle", (1.55, 0.25, 14.30), color_hex="#ff9a38", reach_m=2.5, target_irradiance=0.22, radius=0.09)
    b_lz.add_camera("cam_lz_grazing", (2.25, 0.16, 14.95), (0.68, 0.0, 14.88), lens=44.0, clip_end=200.0)
    astro_panels += render_vork_batch(
        "chavin_v3_astro_lanzon_grazing",
        b_lz,
        [("cam_lz_grazing", "4. Lanzon Champleve Relief Under 0 deg Grazing Duct Beam")],
        bg_hex="#020305",
        samples=64,
    )

    stitch_strip(astro_panels, OUT_DIR / "chavin_v3_archaeoastronomy_lighting.probe.strip.png", cols=2)
    print(f"[Stage 3d Lookdev Done] Rendered 10 textured OpenPBR plates in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
