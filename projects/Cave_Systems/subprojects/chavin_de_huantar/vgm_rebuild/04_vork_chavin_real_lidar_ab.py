"""Step 4 (Chavín VGM Rebuild) — VORK 0.6+ Real-LiDAR Lookdev + Side A (Forma V3) vs Side B (Real-LiDAR VGM) A/B Plate.

Mounts ONLY our pure-C++ Ray-Carved TSDF + Zero-Tear VGM Macro-DAG meshes (ZERO Forma cheats!):
  - `chavin_site_016m_lod0.glb` (155-station 16 cm crumbling ruins, Circular Plaza, B&W Portal,
    Plaza Mayor, rubble, Andean highland turf, bushes & trees with true photographed RGB)
  - `chavin_lanzon_004m_lod0.glb` (18-station 4 cm Lanzón Gallery + real 4.53 m carved granite
    Lanzón Monolith + Cruciform Chamber + connected exterior entrance stairwell)
  - Real 35 km Copernicus GLO-30 Conchucos & Cordillera Blanca skyline ring
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vork_engine as V

SUB_ROOT = STUDIO_ROOT / "projects/Cave_Systems/subprojects/chavin_de_huantar"
OUT_DIR = SUB_ROOT / "vgm_rebuild"
HORIZON_GLB = SUB_ROOT / "forma_src/chavin_conchucos_horizon_ring.glb"
ASTRO_JSON = SUB_ROOT / "blueprints/chavin_archaeoastronomy_kernel.json"
SIDE_A_STRIP = SUB_ROOT / "vork_plates/chavin_v3_textured_hero.probe.strip.png"

SITE_GLB = OUT_DIR / "chavin_site_013m_lod0.glb"
LANZ_GLB = OUT_DIR / "chavin_lanzon_003m_lod0.glb"


def astro_sun_pos_bl(az_true_deg: float, alt_deg: float, tiein: dict, dist_m: float = 3500.0) -> tuple[float, float, float]:
    tn_x, tn_y = tiein["canonical_true_north_unit_xy"]
    te_x, te_y = tiein["canonical_true_east_unit_xy"]
    az_r = math.radians(az_true_deg)
    alt_r = math.radians(alt_deg)
    hx = math.cos(az_r) * tn_x + math.sin(az_r) * te_x
    hy = math.cos(az_r) * tn_y + math.sin(az_r) * te_y
    ch = math.cos(alt_r)
    return (50.3 + dist_m * ch * hx, -17.9 + dist_m * ch * hy, 10.0 + dist_m * math.sin(alt_r))


def add_lanzon_gallery_lights(b: V.VorkSceneBuilder) -> None:
    """Physically cleared neutral-warm gallery illumination (radius=0.05 m, >=0.35 m from stone walls)."""
    # Grazing key raking the real 3cm scanned 4.53m granite Lanzon monolith at (0.0, 0.0, 12.5..17.0)
    b.add_point_light("lanz_key_e", (1.05, -0.35, 14.95), color_hex="#fff7ea", reach_m=4.5, target_irradiance=2.6, radius=0.05)
    b.add_point_light("lanz_fill_s", (0.35, -1.15, 14.35), color_hex="#ffdcb5", reach_m=4.0, target_irradiance=1.1, radius=0.05)
    b.add_point_light("lanz_fill_n", (0.35, +1.15, 14.35), color_hex="#ffdcb5", reach_m=4.0, target_irradiance=1.1, radius=0.05)
    b.add_point_light("lanz_corr_1", (3.8, 0.0, 15.05), color_hex="#ffd29e", reach_m=5.5, target_irradiance=1.35, radius=0.05)
    b.add_point_light("lanz_corr_2", (8.2, 0.0, 15.10), color_hex="#ffd29e", reach_m=6.0, target_irradiance=1.35, radius=0.05)
    b.add_point_light("lanz_cross_c", (13.65, 0.0, 15.10), color_hex="#ffd8a8", reach_m=6.0, target_irradiance=1.35, radius=0.05)
    b.add_point_light("lanz_cross_s", (13.70, -3.5, 15.15), color_hex="#ffdfb4", reach_m=5.5, target_irradiance=1.4, radius=0.05)
    b.add_point_light("lanz_stairs", (16.5, -4.9, 16.50), color_hex="#fff4e4", reach_m=6.0, target_irradiance=2.0, radius=0.07)


def stitch_grid(panels: list[tuple[str, Path]], out_png: Path, cols: int = 4, tw: int = 640, th: int = 360) -> None:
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
        dr.text((x0 + 10, y0 + 10), label, fill=(238, 242, 248))
        dr.rectangle([x0, y0, x0 + tw - 1, y0 + th + bar_h - 1], outline=(72, 84, 100), width=1)
    canvas.save(out_png)
    print(f"[Saved Strip] -> {out_png}")


def main() -> None:
    t0 = time.perf_counter()
    assert SITE_GLB.is_file() and LANZ_GLB.is_file(), "Run 03_build_chavin_vgm_meshes.py first!"
    astro = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    tiein = astro["wgs84_ortho_tiein"]
    sun_morn = astro_sun_pos_bl(97.0, 36.0, tiein)

    b = V.VorkSceneBuilder(width=1280, height=720)
    # Real photographed RGB vertex-color OpenPBR materials (ZERO procedural fake textures!)
    b.mats.register("v_site_lidar_rgb", "#ffffff", rough=0.90, specular_weight=0.14, use_vcol=True)
    b.mats.register("v_lanz_lidar_rgb", "#ffffff", rough=0.86, specular_weight=0.18, use_vcol=True)
    b.mats.leather("v_conchucos_ridge", "#5c685e", rough=0.96, coat=0.0, use_vcol=False)

    b.add_gltf_asset("chavin_site_real", SITE_GLB, loc_bl=(0.0, 0.0, 0.0), materials={"chavin_site_real_lidar": "v_site_lidar_rgb"})
    b.add_gltf_asset("chavin_lanz_real", LANZ_GLB, loc_bl=(0.0, 0.0, 0.0), materials={"chavin_lanzon_real_lidar": "v_lanz_lidar_rgb"})
    b.add_gltf_asset("conchucos_horizon", HORIZON_GLB, loc_bl=(6.20, -17.93, 0.0), materials={"chavin_conchucos_ridge": "v_conchucos_ridge"})

    b.add_env_light("andean_sky", "#9ac0e2", energy=0.68)
    b.add_sun_light("andean_sun", sun_morn, (55.0, -50.0, 10.0), color_hex="#fffaf0", energy=3.8, angle=0.022)
    add_lanzon_gallery_lights(b)
    b.install_depth_mist_compositor(mist_hex="#aec6dc", mist_strength=0.10, vignette=0.06, scene_radius=1200.0)

    # 8 calibrated cameras grounded directly on real tripod poses / clear sightlines!
    cameras = [
        ("v1_aerial",     "1. Aerial Overview (13cm Crumbling Ruins + Turf + Bushes)",    (160.0, -32.0, 39.0), (44.0, -48.0, 10.5), 26.0),
        ("v2_circ_plaza", "2. Circular Plaza (Real Crumbling Orthostats & Shrubs)",       (55.5, -18.5, 11.4),  (34.0, -18.5, 13.0), 24.0),
        ("v3_bw_portal",  "3. Black & White Portal (Real Scanned Facade & Stairs)",       (78.0, -77.5, 10.8),  (63.0, -77.5, 12.6), 28.0),
        ("v4_plaza_veg",  "4. Plaza Mayor & Terraces (Golden Grass, Bushes & Masonry)",   (138.0, -98.0, 8.5),  (72.0, -72.0, 11.0), 26.0),
        ("v5_bldgB_exit", "5. Bldg B Exterior -> Lanzon Entrance Stairwell Connection",   (31.5, -14.0, 18.2),  (16.8, -5.0, 16.8),  26.0),
        ("v6_stair_out",  "6. Inside Lanzon Exit (CHV_LID_126 Looking Out to Daylight)",  (13.70, -4.75, 15.10),(18.8, -5.0, 17.5),  20.0),
        ("v7_lanz_corr",  "7. Lanzon Narrowing Corridor (3cm Watertight Real Masonry)",   (10.8, 0.0, 14.95),   (0.2, 0.0, 14.55),   22.0),
        ("v8_lanz_hero",  "8. 4.53m Lanzon Monolith (3cm Real Scanned Carved Granite)",   (1.25, -0.35, 14.35), (-0.05, 0.0, 14.65), 24.0),
    ]
    for slug, _, pos, tgt, lens in cameras:
        b.add_camera(slug, pos, tgt, lens=lens, clip_end=8000.0)

    doc = b.build_scene_dict(cameras[0][0], bg_hex="#82a6c8")
    vork_dir = OUT_DIR / "vork_real_lidar"
    vork_dir.mkdir(parents=True, exist_ok=True)
    scene_json = b.write_packed(doc, vork_dir, "chavin_real_lidar")

    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [(lbl, "0/1", slug) for slug, lbl, _, _, _ in cameras]
    V.run_vork_probes(b, doc, probes, vork_dir, slug="chavin_real_lidar", profile="std/final", samples=48, cols=4)

    man = json.loads((vork_dir / "chavin_real_lidar.probe.manifest.json").read_text())
    tiles = [(t["label"], Path(t["path"])) for t in man["tiles"]]
    stitch_grid(tiles, OUT_DIR / "chavin_real_lidar_8panel.strip.png", cols=4)

    # Also build Side-by-Side A (Prior Forma V3) vs B (New 100% Real-LiDAR VGM) 5-row Comparison Plate!
    if SIDE_A_STRIP.is_file():
        sa = Image.open(SIDE_A_STRIP).convert("RGB")
        # Side A layout: 3 cols x 2 rows, each cell 640 x (34 + 360) = 640 x 394
        def crop_a(col: int, row: int) -> Image.Image:
            x0, y0 = col * 640, row * 394 + 34
            return sa.crop((x0, y0, x0 + 640, y0 + 360))

        pairs = [
            ("I. Aerial Overview + Conchucos Horizon",          crop_a(0, 0), tiles[0][1]),
            ("II. Sunken Circular Plaza",                       crop_a(1, 0), tiles[1][1]),
            ("III. Black & White Portal (Portada Falconidas)",  crop_a(2, 0), tiles[2][1]),
            ("IV. Lanzon Narrowing Corridor",                   crop_a(0, 1), tiles[6][1]),
            ("V. 4.53m Lanzon Monolith (Cruciform Sanctum)",    crop_a(1, 1), tiles[7][1]),
        ]
        tw, th, bh = 640, 360, 32
        ab = Image.new("RGB", (tw * 2, len(pairs) * (th + bh)), (14, 17, 22))
        dr = ImageDraw.Draw(ab)
        for ri, (title, im_a, p_b) in enumerate(pairs):
            y0 = ri * (th + bh)
            im_b = Image.open(p_b).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            ab.paste(im_a, (0, y0 + bh))
            ab.paste(im_b, (tw, y0 + bh))
            dr.rectangle([0, y0, tw, y0 + bh], fill=(32, 24, 24))
            dr.text((10, y0 + 9), f"SIDE A (Prior Synthetic Forma V3) — {title}", fill=(245, 210, 195))
            dr.rectangle([tw, y0, tw * 2, y0 + bh], fill=(20, 34, 28))
            dr.text((tw + 10, y0 + 9), f"SIDE B (100% Real-LiDAR Ray-TSDF + VGM) — {title}", fill=(195, 250, 215))
            dr.rectangle([0, y0, tw - 1, y0 + th + bh - 1], outline=(72, 80, 94))
            dr.rectangle([tw, y0, tw * 2 - 1, y0 + th + bh - 1], outline=(72, 94, 82))
        ab_out = OUT_DIR / "chavin_ab_forma_vs_real_lidar.png"
        ab.save(ab_out)
        print(f"[Saved A/B Comparison] -> {ab_out}")

    print(f"[VORK DONE] Rendered 8 panels + A/B comparison in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
