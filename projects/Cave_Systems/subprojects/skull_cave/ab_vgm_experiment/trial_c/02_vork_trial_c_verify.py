"""Trial C — Step 2: Sequential VORK 0.6.3 Verification of All 6 Trial C Engineering Fixes.

Renders sequentially on the single 8 GB RX 7600 (every pass passes `vork_check(..., shaders=True)`):
  1. Zero-Crack Multi-Tau + Frustum/Zone Occlusion Matrix on Vista II:
       - `LOD0` (1.71M tris)
       - `Cut1px` (1.15M tris, boundary-edge locked)
       - `Cut4px` (681k tris, -60.3%, tau=4.0px stress test)
       - `Cut1px Frustum+Zone Culled` (409k tris, -76.1% overdraw cut)
     -> Computes exact PSNR / SSIM / MAE / Sky-Crack Pixels for all 3 cuts vs LOD0!
  2. Vista III Geological Truth (3-way Side A vs Side B vs Trial C comparison strip)
  3. Issue #2 Sharp Stratigraphic Contact Proof (`COLOR_0`-only vs UV-decoupled at -95% decimation)
  4. Issue #6 2.5D Nadir Airborne LiDAR + 0.400m Monograph Sunken Sanctuary + Plinth Skirt + 1-Bit Cutout
     (Raw Bare-Earth LiDAR vs Reconstructed Sanctuary side-by-side!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F
import vgm_core.vork_engine as V

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "skull_cave"
FORMA_DIR = SUB_ROOT / "forma_src"
VORK_A_DIR = SUB_ROOT / "vork_plates"
EXP_DIR = SUB_ROOT / "ab_vgm_experiment"
TC_DIR = EXP_DIR / "trial_c"
OUT_DIR = TC_DIR / "vork_out"


def draw_banner(img: Image.Image, text: str, bg=(18, 22, 28), fg=(240, 245, 250)) -> Image.Image:
    h_bar = 38
    out = Image.new("RGB", (img.width, img.height + h_bar), bg)
    out.paste(img, (0, h_bar))
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("/usr/share/fonts/google-carlito-fonts/Carlito-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    d.text((12, 8), text, fill=fg, font=font)
    return out


def add_cave_lights_trial_c(b: V.VorkSceneBuilder, anc: dict) -> None:
    """Identical cave rig to Side A/B, with torch_bounce_2 nudged 0.85m north & calibrated so south red tuff never clips white."""
    b.add_env_light("high_desert_sky", "#5a7ca0", energy=0.85)
    b.add_sun_light("california_sun", (-1600.0, -1100.0, 1450.0), (40.0, 0.0, -10.0), color_hex="#fff0d6", energy=3.8, angle=0.025)
    ice_z = anc["skull_v2_meta"]["vault"]["ice_z"]

    b.add_point_light("portal_daylight_bounce", (16.0, 13.5, -11.5), color_hex="#9cc8ee", reach_m=50.0, target_irradiance=9.5, radius=2.4)
    b.add_point_light("upper_vault_lantern_1", (38.0, 17.5, -13.0), color_hex="#ffba6e", reach_m=42.0, target_irradiance=6.8, radius=0.45)
    b.add_point_light("upper_vault_lantern_2", (66.0, 17.5, -13.5), color_hex="#ffb464", reach_m=42.0, target_irradiance=6.2, radius=0.45)
    b.add_point_light("upper_vault_lantern_3", (98.0, 13.0, -13.5), color_hex="#ffad58", reach_m=40.0, target_irradiance=5.8, radius=0.45)

    for ti, (tx, ty, tz) in enumerate(anc["skull_v2_meta"]["torch_lights_bl"]):
        # Move south-wall East Ice Room torch (ti==2, x=151, y=3.6) slightly toward centerline so red tuff never blows out!
        ny = (ty + 1.15) if ti == 2 else (ty + 0.35)
        irr = 3.8 if ti in (2, 3) else 5.2
        b.add_point_light(f"torch_bounce_{ti}", (tx, ny, tz + 0.45), color_hex="#ff9a38", reach_m=24.0, target_irradiance=irr, radius=0.28)

    b.add_point_light("east_ice_cold_fill", (151.0, 6.8, ice_z + 3.6), color_hex="#7cb8d8", reach_m=28.0, target_irradiance=2.6, radius=1.2)
    b.add_point_light("west_ice_cold_fill", (71.0, 11.2, -33.6), color_hex="#7cc0e0", reach_m=26.0, target_irradiance=4.4, radius=1.0)


def render_cave_shot(
    anc: dict,
    *,
    vault_glb: Path,
    surf_glb: Path,
    cam_slug: str,
    slug: str,
    label: str,
    samples: int = 32,
) -> tuple[Image.Image, float]:
    b = V.VorkSceneBuilder(width=1280, height=720)
    b.mats.register("v_outer_basalt", "#4a423a", rough=0.92, specular_weight=0.14, coat=0.0, use_vcol=False)
    b.mats.register("v_vault_vcol", "#ffffff", rough=0.92, specular_weight=0.14, coat=0.0, use_vcol=True)
    b.mats.register("v_talus_boulder", "#443b34", rough=0.90, specular_weight=0.16, coat=0.0, use_vcol=False)
    b.mats.metal("v_ice_mirror", "#92c8dc", rough=0.06, metal=0.45, use_vcol=False)
    b.mats.leather("v_stair_timber", "#5e4732", rough=0.80, coat=0.04, use_vcol=False)
    b.mats.metal("v_handrail_steel", "#40464d", rough=0.48, metal=0.58, use_vcol=False)
    b.mats.dual_emitter_mesh("v_torch_flame", "#ff9e38", luminance=2.4, rough=0.18)

    rc = b.mats.audit_roughness_contrast(["v_vault_vcol", "v_talus_boulder"], ["v_ice_mirror"], min_delta_r=0.55)
    assert rc.get("ok", True), rc

    craft_mats = {
        "skull_portal_basalt_apron": "v_outer_basalt",
        "skull_perennial_ice": "v_ice_mirror",
        "skull_stair_timber": "v_stair_timber",
        "skull_handrail_steel": "v_handrail_steel",
        "skull_torch_flame": "v_torch_flame",
    }
    b.add_gltf_asset("skull_c_surface_1m", surf_glb, loc_bl=(0.0, 0.0, 0.0))
    vault_mats = {"skull_b_vault_continuous": "v_vault_vcol"}
    if "culled" not in vault_glb.name:
        vault_mats["skull_perennial_ice"] = "v_ice_mirror"
    b.add_gltf_asset(
        "skull_c_tls_vault",
        vault_glb,
        loc_bl=(0.0, 0.0, 0.0),
        materials=vault_mats,
    )
    b.add_gltf_asset("skull_outer_2400m", FORMA_DIR / "skull_airborne_outer_2400m.glb", loc_bl=(0.0, 0.0, 0.0))
    b.add_gltf_asset("skull_cascade_horizon", FORMA_DIR / "skull_cascade_modoc_horizon_ring.glb", loc_bl=(0.0, 0.0, 0.0))
    F.mount_forma_in_vork(b, "skull_b_forma_craft", EXP_DIR / "skull_b_forma_craft.glb", materials=craft_mats, loc_bl=(0.0, 0.0, 0.0))

    talus_data = json.loads((EXP_DIR / "skull_b_talus_instances.json").read_text(encoding="utf-8"))
    arch_paths = [EXP_DIR / a["glb"] for a in talus_data["archetypes"]]
    for i, inst in enumerate(talus_data["instances"]):
        px, py, pz = inst["pos_forma"]
        rx, ry, rz = inst["rot_deg_forma"]
        b.add_gltf_asset(
            f"talus_boulder_{i:03d}", arch_paths[inst["archetype_idx"]],
            loc_bl=(px, py, pz), rot_deg_bl=(rx, ry, rz), scale=float(inst["scale"]),
            materials={"skull_talus_boulder": "v_talus_boulder"},
        )

    add_cave_lights_trial_c(b, anc)
    b.install_depth_mist_compositor(mist_hex="#5d7388", mist_strength=0.14, vignette=0.12, scene_radius=1200.0)

    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    v = v_by_slug[cam_slug]
    pos = list(v["forma_bl"]["pos"])
    pos[2] += float(v["eye_height"])
    tgt = list(v["forma_bl"]["target"])
    if cam_slug == "vista_03_ice_floor_eye":
        pos[0], pos[1], pos[2] = 144.2, 6.5, -28.6
    lens = 22.0 if "vault" in cam_slug or "ice" in cam_slug else 28.0
    b.add_camera(cam_slug, tuple(pos), tuple(tgt), lens=lens, clip_end=9000.0)

    pass_dir = OUT_DIR / slug
    pass_dir.mkdir(parents=True, exist_ok=True)
    doc = b.build_scene_dict(cam_slug, bg_hex="#6888ab")
    scene_json = b.write_packed(doc, pass_dir, slug)
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    assert chk.get("ok", True), chk
    V.run_vork_probes(b, doc, [(label, "0/1", cam_slug)], pass_dir, slug=slug, profile="std/final", samples=samples, cols=1)
    man = json.loads((pass_dir / f"{slug}.probe.manifest.json").read_text(encoding="utf-8"))
    tile = man["tiles"][0]
    return Image.open(tile["path"]).convert("RGB"), float(tile["seconds"])


def render_stratigraphic_proof() -> Path:
    b = V.VorkSceneBuilder(width=1280, height=720)
    b.add_env_light("studio_sky", "#3c4858", energy=0.55)
    b.add_sun_light("raking_sun", (14.0, -24.0, 14.0), (0.0, 0.0, 1.6), color_hex="#fff2dc", energy=3.8, angle=0.02)
    b.mats.register("v_strat_vcol", "#ffffff", rough=0.86, specular_weight=0.14, coat=0.0, use_vcol=True)
    b.mats.register("v_floor", "#1c2026", rough=0.90, specular_weight=0.10, coat=0.0, use_vcol=False)

    fv = np.array([[-25, -25, -0.02], [25, -25, -0.02], [25, 25, -0.02], [-25, 25, -0.02]], dtype=np.float32)
    ff = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    b.add_mesh("studio_floor", fv, ff, "v_floor")

    b.add_gltf_asset("strat_vcol", TC_DIR / "strat_vcol_dec95.glb", loc_bl=(-4.0, 0.0, 0.0), materials={"strat_vcol_only": "v_strat_vcol"})
    b.add_gltf_asset("strat_uv", TC_DIR / "strat_uv_dec95.glb", loc_bl=(4.0, 0.0, 0.0))

    b.add_camera("cam_vcol", (-4.0, -6.4, 1.65), (-4.0, 0.0, 1.55), lens=38.0, clip_end=200.0)
    b.add_camera("cam_uv", (4.0, -6.4, 1.65), (4.0, 0.0, 1.55), lens=38.0, clip_end=200.0)

    pass_dir = OUT_DIR / "tc_strat"
    pass_dir.mkdir(parents=True, exist_ok=True)
    probes = [
        ("COLOR_0 Only at -95% Decimation (Strata Bleed & Zig-Zag)", "0/1", "cam_vcol"),
        ("UV-Decoupled Material on EXACT SAME -95% Geometry (Razor-Sharp)", "0/1", "cam_uv"),
    ]
    doc = b.build_scene_dict("cam_vcol", bg_hex="#141820")
    scene_json = b.write_packed(doc, pass_dir, "tc_strat")
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    assert chk.get("ok", True), chk
    strip = Path(V.run_vork_probes(b, doc, probes, pass_dir, slug="tc_strat", profile="std/final", samples=32, cols=2))
    out_p = OUT_DIR / "trial_c_strat_vcol_vs_uv.png"
    Image.open(strip).save(out_p)
    return out_p


def render_monograph_generalization() -> Path:
    """Render Raw 1.0m Bare-Earth Nadir LiDAR vs Reconstructed 0.400m Thin-Walled Sanctuary + Plinth Skirt + 1-Bit Cutout!"""
    mono_meta = json.loads((TC_DIR / "trial_c_assets_summary.json").read_text(encoding="utf-8"))["monograph_generalization"]
    cx, cy = mono_meta["site_center"]
    z_med = 0.5 * (mono_meta["site_z_min"] + mono_meta["site_z_max"])

    imgs = []
    for tag, surf_glb, add_mono, banner, bg in [
        ("mono_raw", TC_DIR / "skull_c_surf_raw_lod0.glb", False, "2.5D Nadir LiDAR Alone — Raw Sloped 1.0m Modoc Basalt Terrain", (36, 22, 22)),
        ("mono_recon", TC_DIR / "skull_c_surf_mono_cutout.glb", True, "Layer 1 (1-Bit Cutout) + Layer 2 Forma 0.400m Walls & 2.2m Plinth Skirt", (18, 36, 26)),
    ]:
        b = V.VorkSceneBuilder(width=1280, height=720)
        b.add_env_light("high_desert_sky", "#5a7ca0", energy=0.85)
        b.add_sun_light("california_sun", (-1600.0, -1100.0, 1450.0), (cx, cy, z_med), color_hex="#fff0d6", energy=3.9, angle=0.025)
        b.add_gltf_asset("surf_1m", surf_glb, loc_bl=(0.0, 0.0, 0.0))
        b.add_gltf_asset("outer_plain", FORMA_DIR / "skull_airborne_outer_2400m.glb", loc_bl=(0.0, 0.0, 0.0))
        if add_mono:
            b.mats.register("v_mono_wall", "#a69780", rough=0.86, specular_weight=0.14, coat=0.0, use_vcol=False)
            b.mats.register("v_mono_plinth", "#585046", rough=0.90, specular_weight=0.12, coat=0.0, use_vcol=False)
            b.mats.register("v_mono_floor", "#7c7264", rough=0.88, specular_weight=0.14, coat=0.0, use_vcol=False)
            b.mats.register("v_mono_lintel", "#c2b094", rough=0.80, specular_weight=0.16, coat=0.0, use_vcol=False)
            F.mount_forma_in_vork(
                b, "monograph_sanctuary", TC_DIR / "monograph_sanctuary_040m.glb",
                materials={
                    "mono_masonry_wall": "v_mono_wall",
                    "mono_plinth_skirt": "v_mono_plinth",
                    "mono_court_paving": "v_mono_floor",
                    "mono_carved_lintel": "v_mono_lintel",
                },
                loc_bl=(0.0, 0.0, 0.0),
            )
        # Crisp 3/4 oblique camera looking through the 0.400m south portal directly into the sunken court & sloped plinth!
        b.add_camera("cam_mono", (cx - 13.5, cy - 17.5, z_med + 10.2), (cx + 0.5, cy + 0.5, z_med + 0.4), lens=32.0, clip_end=5000.0)
        pass_dir = OUT_DIR / tag
        pass_dir.mkdir(parents=True, exist_ok=True)
        doc = b.build_scene_dict("cam_mono", bg_hex="#6888ab")
        scene_json = b.write_packed(doc, pass_dir, tag)
        chk = V.vork_check(scene_json, profile="std/final", shaders=True)
        assert chk.get("ok", True), chk
        V.run_vork_probes(b, doc, [(banner, "0/1", "cam_mono")], pass_dir, slug=tag, profile="std/final", samples=32, cols=1)
        man = json.loads((pass_dir / f"{tag}.probe.manifest.json").read_text(encoding="utf-8"))
        im = Image.open(man["tiles"][0]["path"]).convert("RGB")
        imgs.append(draw_banner(im.resize((720, 405), Image.Resampling.LANCZOS), banner, bg=bg))

    out_im = Image.new("RGB", (720 * 2 + 8, imgs[0].height), (10, 12, 16))
    out_im.paste(imgs[0], (0, 0))
    out_im.paste(imgs[1], (728, 0))
    out_p = OUT_DIR / "trial_c_monograph_25d_plinth.png"
    out_im.save(out_p)
    return out_p


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors_v2.json")

    # 1. Zero-Crack Multi-Tau + Frustum/Zone Culled Matrix on Vista II!
    im_lod0, t_l0 = render_cave_shot(
        anc, vault_glb=TC_DIR / "skull_c_tls_lod0.glb", surf_glb=TC_DIR / "skull_c_surf_raw_lod0.glb",
        cam_slug="vista_02_upper_vault_tls", slug="tc_v2_lod0", label="LOD0 (1.71M)",
    )
    im_c1, t_c1 = render_cave_shot(
        anc, vault_glb=TC_DIR / "skull_c_tls_cut1px.glb", surf_glb=TC_DIR / "skull_c_surf_raw_lod0.glb",
        cam_slug="vista_02_upper_vault_tls", slug="tc_v2_cut1px", label="Cut 1.0px (1.15M)",
    )
    im_c4, t_c4 = render_cave_shot(
        anc, vault_glb=TC_DIR / "skull_c_tls_cut4px.glb", surf_glb=TC_DIR / "skull_c_surf_raw_lod0.glb",
        cam_slug="vista_02_upper_vault_tls", slug="tc_v2_cut4px", label="Cut 4.0px (681k)",
    )
    im_cul, t_cul = render_cave_shot(
        anc, vault_glb=TC_DIR / "skull_c_tls_cut1px_culled.glb", surf_glb=TC_DIR / "skull_c_surf_raw_lod0.glb",
        cam_slug="vista_02_upper_vault_tls", slug="tc_v2_culled", label="Cut 1.0px Frustum+Zone (409k)",
    )

    arr0 = np.asarray(im_lod0, dtype=np.float32)
    cut_metrics: dict[str, Any] = {"lod0_sec": round(t_l0, 3)}
    tiles_2x2 = [draw_banner(im_lod0.resize((640, 360), Image.Resampling.LANCZOS), f"LOD0 Truth (1,714k tris | {t_l0:.2f}s)")]
    for key, im_x, tx, name in [
        ("cut1px", im_c1, t_c1, "Cut tau=1.0px (1,154k)"),
        ("cut4px", im_c4, t_c4, "Cut tau=4.0px (681k, -60%)"),
        ("cut1px_culled", im_cul, t_cul, "Frustum+Zone Cut (409k, -76%)"),
    ]:
        arrx = np.asarray(im_x, dtype=np.float32)
        psnr = float(peak_signal_noise_ratio(arr0, arrx, data_range=255.0))
        ssim = float(structural_similarity(arr0, arrx, data_range=255.0, channel_axis=2))
        mae = float(np.abs(arr0 - arrx).mean())
        cracks = int(np.sum((arrx.mean(axis=2) - arr0.mean(axis=2)) > 90.0))
        cut_metrics[key] = {"psnr_db": round(psnr, 2), "ssim": round(ssim, 4), "mae_u8": round(mae, 3), "sky_crack_pixels": cracks, "sec": round(tx, 3)}
        print(f"  [Trial C Cut Audit | {key:13s}] PSNR={psnr:.2f} dB | SSIM={ssim:.4f} | MAE={mae:.2f} | Cracks={cracks} | {tx:.2f}s")
        tiles_2x2.append(draw_banner(
            im_x.resize((640, 360), Image.Resampling.LANCZOS),
            f"{name} | PSNR {psnr:.1f}dB SSIM {ssim:.4f} Cracks={cracks}",
            bg=(18, 36, 26) if cracks == 0 else (48, 18, 18),
        ))

    grid_cuts = Image.new("RGB", (640 * 2 + 8, tiles_2x2[0].height * 2 + 8), (10, 12, 16))
    grid_cuts.paste(tiles_2x2[0], (0, 0))
    grid_cuts.paste(tiles_2x2[1], (648, 0))
    grid_cuts.paste(tiles_2x2[2], (0, tiles_2x2[0].height + 8))
    grid_cuts.paste(tiles_2x2[3], (648, tiles_2x2[0].height + 8))
    grid_cuts.save(OUT_DIR / "trial_c_zero_cracks_tau4_culled.png")

    # 2. Vista III 3-Way Geological Truth Strip (Side A vs Side B vs Trial C!)
    im_c_v3, t_v3 = render_cave_shot(
        anc, vault_glb=TC_DIR / "skull_c_tls_lod0.glb", surf_glb=TC_DIR / "skull_c_surf_raw_lod0.glb",
        cam_slug="vista_03_ice_floor_eye", slug="tc_v3_geology", label="Trial C — Vista III Corrected Geology",
    )
    exp_a = Image.open(VORK_A_DIR / "skull_v2_explorable.probe.strip.png").convert("RGB")
    im_a_v3 = exp_a.crop((0, exp_a.height // 2, exp_a.width // 2, exp_a.height))
    im_b_v3 = Image.open(EXP_DIR / "vork_out/side_b_hero_lod0/probes/Side B — III. Lower Ice & Red Tuff (0.15m TLS Continuous COLOR_0).png").convert("RGB")

    pw, ph = 540, 304
    t_a = draw_banner(im_a_v3.resize((pw, ph), Image.Resampling.LANCZOS), "SIDE A — 0.55m Hard Sawtooth Cut", bg=(40, 20, 20))
    t_b = draw_banner(im_b_v3.resize((pw, ph), Image.Resampling.LANCZOS), "SIDE B — False Frost Climb + Clipped Torch", bg=(42, 34, 18))
    t_c = draw_banner(im_c_v3.resize((pw, ph), Image.Resampling.LANCZOS), "TRIAL C — Strict Flat Ice + Matte Basalt + Red Tuff", bg=(18, 38, 26))
    v3_abc = Image.new("RGB", (pw * 3 + 16, t_a.height), (10, 12, 16))
    v3_abc.paste(t_a, (0, 0))
    v3_abc.paste(t_b, (pw + 8, 0))
    v3_abc.paste(t_c, (pw * 2 + 16, 0))
    v3_abc.save(OUT_DIR / "trial_c_vista_iii_abc.png")

    # 3. Sharp Stratigraphic Contact (-95% COLOR_0 vs UV-Decoupled)
    strat_p = render_stratigraphic_proof()

    # 4. 2.5D Nadir Airborne LiDAR + 0.400m Thin-Walled Monograph Sanctuary + Plinth Skirt + 1-Bit Cutout
    mono_p = render_monograph_generalization()

    report = {
        "vista_ii_cuts": cut_metrics,
        "vista_iii_trial_c_sec": round(t_v3, 3),
        "outputs": {
            "cuts_matrix": str(OUT_DIR / "trial_c_zero_cracks_tau4_culled.png"),
            "vista_iii_abc": str(OUT_DIR / "trial_c_vista_iii_abc.png"),
            "strat_proof": str(strat_p),
            "monograph_25d": str(mono_p),
        },
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    (TC_DIR / "trial_c_vork_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[02_vork_trial_c_verify DONE] in {report['total_sec']:.2f}s")


if __name__ == "__main__":
    main()
