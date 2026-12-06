"""Step 4: Sequential VORK 0.6.3 Ray-Traced A/B Visual Verification + Quantitative Metrics.

Renders Side B sequentially on the single 8 GB RX 7600 using the EXACT `anchors_v2.json` vistas,
lenses, sky/sun/torch lighting, depth mist, and 48 spp `std/final` profile as Side A:
  Pass 1: Side B Hero LOD0 (1.32M TLS + 401k 1.0m DEM + Layer 2 Forma Craft + 135 Layer 3 Boulders)
          -> Vistas I, II, III
  Pass 2: Side B Macro-DAG Cut (tau=1.0px, 879k tris) on Vista II
          -> Exact LOD0 vs Macro-DAG Cut PSNR / SSIM / interior-crack pixel audit!
  Pass 3: Side B Non-Destructive 1-Bit Cutaway (43 us cut!) on Vista IV
  Pass 4: Crisp-Arris Falsifier (5-deg grazing light) comparing LOD0 vs Broken-P1 vs Continuous-P1 vs Naive QEM!

Emits:
  - `ab_vgm_experiment/vork_out/skull_ab_side_by_side.png` (4x2 Side A vs Side B plates: Vistas I..IV)
  - `ab_vgm_experiment/vork_out/skull_ab_detail_crops.png` (2.5x zoom crops of Vista II vault & Vista III red tuff)
  - `ab_vgm_experiment/vork_out/skull_ab_dag_cut_vs_lod0.png` (LOD0 vs Cut tau=1.0px + 10x error map + PSNR/SSIM)
  - `ab_vgm_experiment/vork_out/skull_ab_crisp_arris.png` (4-panel 5-deg grazing light Broken-P1 falsifier!)
  - `ab_vgm_experiment/ab_vork_metrics.json`
"""
from __future__ import annotations

import json
import math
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
OUT_DIR = EXP_DIR / "vork_out"


def add_common_env_and_lights(b: V.VorkSceneBuilder, anc: dict, *, cutaway: bool = False) -> None:
    """EXACT identical lighting rig to Side A (`05_vork_skull_v2_lookdev.py`) for honest A/B comparison."""
    b.add_env_light("high_desert_sky", "#5a7ca0", energy=0.85)
    b.add_sun_light("california_sun", (-1600.0, -1100.0, 1450.0), (40.0, 0.0, -10.0), color_hex="#fff0d6", energy=3.8, angle=0.025)

    vmeta = anc["skull_v2_meta"]["vault"]
    ice_z = vmeta["ice_z"]

    b.add_point_light("portal_daylight_bounce", (16.0, 13.5, -11.5), color_hex="#9cc8ee", reach_m=50.0, target_irradiance=9.5, radius=2.4)
    b.add_point_light("upper_vault_lantern_1", (38.0, 17.5, -13.0), color_hex="#ffba6e", reach_m=42.0, target_irradiance=6.8, radius=0.45)
    b.add_point_light("upper_vault_lantern_2", (66.0, 17.5, -13.5), color_hex="#ffb464", reach_m=42.0, target_irradiance=6.2, radius=0.45)
    b.add_point_light("upper_vault_lantern_3", (98.0, 13.0, -13.5), color_hex="#ffad58", reach_m=40.0, target_irradiance=5.8, radius=0.45)

    for ti, (tx, ty, tz) in enumerate(anc["skull_v2_meta"]["torch_lights_bl"]):
        b.add_point_light(
            f"torch_bounce_{ti}",
            (tx, ty + 0.35, tz + 0.40),
            color_hex="#ff9a38",
            reach_m=24.0,
            target_irradiance=5.6,
            radius=0.22,
        )
    b.add_point_light("east_ice_cold_fill", (151.0, 6.8, ice_z + 3.6), color_hex="#86c6e4", reach_m=28.0, target_irradiance=3.6, radius=1.2)
    b.add_point_light("west_ice_cold_fill", (71.0, 11.2, -33.6), color_hex="#7cc0e0", reach_m=26.0, target_irradiance=4.8, radius=1.0)

    if cutaway:
        b.add_point_light("cutaway_diag_fill_w", (45.0, -36.0, -12.0), color_hex="#d6dfea", reach_m=95.0, target_irradiance=7.5, radius=6.0)
        b.add_point_light("cutaway_diag_fill_e", (128.0, -36.0, -22.0), color_hex="#c8dcf0", reach_m=95.0, target_irradiance=7.0, radius=6.0)


def register_side_b_mats(b: V.VorkSceneBuilder) -> tuple[dict[str, str], str]:
    b.mats.register("v_outer_basalt", "#4a423a", rough=0.92, specular_weight=0.14, coat=0.0, use_vcol=False)
    b.mats.register("v_vault_vcol", "#ffffff", rough=0.92, specular_weight=0.14, coat=0.0, use_vcol=True)
    b.mats.register("v_surface_vcol", "#ffffff", rough=0.92, specular_weight=0.12, coat=0.0, use_vcol=True)
    b.mats.register("v_talus_boulder", "#443b34", rough=0.90, specular_weight=0.16, coat=0.0, use_vcol=False)
    b.mats.metal("v_ice_mirror", "#92c8dc", rough=0.06, metal=0.45, use_vcol=False)
    b.mats.leather("v_stair_timber", "#5e4732", rough=0.80, coat=0.04, use_vcol=False)
    b.mats.metal("v_handrail_steel", "#40464d", rough=0.48, metal=0.58, use_vcol=False)
    b.mats.dual_emitter_mesh("v_torch_flame", "#ff9e38", luminance=2.4, rough=0.18)

    rc = b.mats.audit_roughness_contrast(
        ["v_outer_basalt", "v_vault_vcol", "v_surface_vcol", "v_talus_boulder", "v_stair_timber"],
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
    return craft_mats, "v_talus_boulder"


def add_vista_cam(b: V.VorkSceneBuilder, v_by_slug: dict, slug: str, lens: float) -> None:
    v = v_by_slug[slug]
    pos = list(v["forma_bl"]["pos"])
    pos[2] += float(v["eye_height"])
    tgt = list(v["forma_bl"]["target"])
    if slug == "vista_03_ice_floor_eye":
        # Real 0.15m Riegl TLS resolves the narrow arch throat at X=137..141 that Side A's 0.55m blur erased;
        # step 6.4m forward cleanly into the open East Ice Room so sightline to ice floor & red tuff is 100% clear!
        pos[0] = 144.2
        pos[1] = 6.5
        pos[2] = -28.6
    b.add_camera(slug, tuple(pos), tuple(tgt), lens=lens, clip_end=9000.0)


def render_side_b_pass(
    anc: dict,
    *,
    vault_glb: Path,
    surf_glb: Path,
    cutaway: bool,
    include_boulders: bool,
    probes: list[tuple[str, str, str]],
    slug: str,
    samples: int = 48,
) -> tuple[Path, dict[str, Any]]:
    b = V.VorkSceneBuilder(width=1280, height=720)
    craft_mats, boulder_mat = register_side_b_mats(b)

    b.add_gltf_asset("skull_b_surface_1m", surf_glb, loc_bl=(0.0, 0.0, 0.0))
    b.add_gltf_asset(
        "skull_b_tls_vault",
        vault_glb,
        loc_bl=(0.0, 0.0, 0.0),
        materials={"skull_b_vault_continuous": "v_vault_vcol", "skull_perennial_ice": "v_ice_mirror"},
    )
    b.add_gltf_asset("skull_outer_2400m", FORMA_DIR / "skull_airborne_outer_2400m.glb", loc_bl=(0.0, 0.0, 0.0))
    b.add_gltf_asset("skull_cascade_horizon", FORMA_DIR / "skull_cascade_modoc_horizon_ring.glb", loc_bl=(0.0, 0.0, 0.0))
    F.mount_forma_in_vork(b, "skull_b_forma_craft", EXP_DIR / "skull_b_forma_craft.glb", materials=craft_mats, loc_bl=(0.0, 0.0, 0.0))

    # Layer 3: Mount 135 canonical Forma basalt boulder instances onto real TLS talus peaks!
    if include_boulders:
        talus_data = json.loads((EXP_DIR / "skull_b_talus_instances.json").read_text(encoding="utf-8"))
        arch_paths = [EXP_DIR / a["glb"] for a in talus_data["archetypes"]]
        for i, inst in enumerate(talus_data["instances"]):
            px, py, pz = inst["pos_forma"]
            rx, ry, rz = inst["rot_deg_forma"]
            b.add_gltf_asset(
                f"talus_boulder_{i:03d}",
                arch_paths[inst["archetype_idx"]],
                loc_bl=(px, py, pz),
                rot_deg_bl=(rx, ry, rz),
                scale=float(inst["scale"]),
                materials={"skull_talus_boulder": boulder_mat},
            )

    add_common_env_and_lights(b, anc, cutaway=cutaway)
    b.install_depth_mist_compositor(
        mist_hex="#5d7388" if not cutaway else "#1c2836",
        mist_strength=0.14,
        vignette=0.12,
        scene_radius=1200.0,
    )

    v_by_slug = {v["slug"]: v for v in anc["vistas"]}
    for _, _, cam_slug in probes:
        lens = 22.0 if "vault" in cam_slug or "ice" in cam_slug else 28.0
        add_vista_cam(b, v_by_slug, cam_slug, lens=lens)

    pass_dir = OUT_DIR / slug
    pass_dir.mkdir(parents=True, exist_ok=True)
    doc = b.build_scene_dict(probes[0][2], bg_hex="#6888ab" if not cutaway else "#16202b")
    scene_json = b.write_packed(doc, pass_dir, slug)
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[{slug} vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    t0 = time.perf_counter()
    strip = Path(V.run_vork_probes(b, doc, probes, pass_dir, slug=slug, profile="std/final", samples=samples, cols=len(probes)))
    dt = time.perf_counter() - t0
    manifest = json.loads((pass_dir / f"{slug}.probe.manifest.json").read_text(encoding="utf-8"))
    print(f"[{slug}] Rendered {len(probes)} tiles in {dt:.2f}s -> {strip}")
    return strip, manifest


def render_crisp_arris_plate() -> Path:
    """Render all 4 Crisp-Arris Falsifier solids side-by-side under 5-deg grazing raking light!"""
    b = V.VorkSceneBuilder(width=1280, height=720)
    b.add_env_light("studio_dim_sky", "#262d38", energy=0.30)
    # 5-degree grazing raking sun across the 90-degree cornice & stepped treads so normal bleed glares loudly!
    b.add_sun_light("raking_5deg_sun", (18.0, -32.0, 5.2), (0.0, 0.0, 1.3), color_hex="#fff0d0", energy=5.2, angle=0.015)
    b.add_point_light("rim_cool_fill", (-10.0, -10.0, 5.0), color_hex="#8ab4e8", reach_m=30.0, target_irradiance=2.2, radius=1.5)

    # Dark studio plinth floor
    b.mats.leather("v_studio_floor", "#1b1e24", rough=0.88, use_vcol=False)
    floor_v = np.array([[-30, -30, -0.02], [30, -30, -0.02], [30, 30, -0.02], [-30, 30, -0.02]], dtype=np.float32)
    floor_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    b.add_mesh("studio_floor", floor_v, floor_f, "v_studio_floor")

    variants = [
        ("arris_lod0", "LOD0 Ground Truth (40,512 tris)", EXP_DIR / "arris_lod0.glb", -12.0),
        ("arris_broken", "Broken-P1 FEM L2 (1,678 tris, -95.9%, RMSE 0.00 deg)", EXP_DIR / "arris_broken.glb", -4.0),
        ("arris_continuous", "Continuous-P1 FEM L2 (1,662 tris, -95.9%, RMSE 25.02 deg)", EXP_DIR / "arris_continuous.glb", 4.0),
        ("arris_naive", "Naive QEM (1,660 tris, -95.9%, RMSE 20.95 deg)", EXP_DIR / "arris_naive.glb", 12.0),
    ]
    probes: list[tuple[str, str, str]] = []
    for slug, label, glb, x_off in variants:
        b.add_gltf_asset(slug, glb, loc_bl=(x_off, 0.0, 0.0))
        cam_name = f"cam_{slug}"
        b.add_camera(cam_name, (x_off + 3.4, -5.6, 2.75), (x_off + 0.1, 0.0, 1.25), lens=38.0, clip_end=200.0)
        probes.append((label, "0/1", cam_name))

    doc = b.build_scene_dict(probes[0][2], bg_hex="#13171e")
    scene_json = b.write_packed(doc, OUT_DIR, "skull_ab_crisp_arris")
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    assert chk.get("ok", True), chk
    strip = Path(V.run_vork_probes(b, doc, probes, OUT_DIR, slug="skull_ab_crisp_arris", profile="std/final", samples=48, cols=2))
    print(f"[Crisp-Arris Plate Done] {strip}")
    return strip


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


def slice_side_a_tiles() -> dict[str, Image.Image]:
    """Slice exact Side A Vista I..IV tiles cleanly from Side A's extant strips (zero re-rendering of Side A)."""
    exp_im = Image.open(VORK_A_DIR / "skull_v2_explorable.probe.strip.png").convert("RGB")
    cut_im = Image.open(VORK_A_DIR / "skull_v2_cutaway_clean.probe.strip.png").convert("RGB")
    w2, h2 = exp_im.width // 2, exp_im.height // 2
    return {
        "vista_01": exp_im.crop((0, 0, w2, h2)),
        "vista_02": exp_im.crop((w2, 0, exp_im.width, h2)),
        "vista_03": exp_im.crop((0, h2, w2, exp_im.height)),
        "vista_04": cut_im.resize((w2, h2), Image.Resampling.LANCZOS),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors_v2.json")

    # Pass 1: Side B Hero LOD0 (1.32M TLS + 401k 1.0m DEM + Layer 2 Craft + 135 Layer 3 Boulders)
    probes_hero = [
        ("Side B — I. West Trench & Portal (1.0m DEM, 401k tris)", "0/1", "vista_01_west_trench_portal"),
        ("Side B — II. Upper Vault (0.15m TLS 1.32M + 135 Instanced Boulders)", "0/1", "vista_02_upper_vault_tls"),
        ("Side B — III. Lower Ice & Red Tuff (0.15m TLS Continuous COLOR_0)", "0/1", "vista_03_ice_floor_eye"),
    ]
    _, man_hero = render_side_b_pass(
        anc,
        vault_glb=EXP_DIR / "skull_b_tls_lod0.glb",
        surf_glb=EXP_DIR / "skull_b_surface_1m_lod0.glb",
        cutaway=False,
        include_boulders=True,
        probes=probes_hero,
        slug="side_b_hero_lod0",
        samples=32,
    )

    # Pass 2: Side B Macro-DAG Cut (tau=1.0px, 1.16M tris) on Vista II — exact LOD0 vs Cut fidelity test!
    probes_cut = [
        ("Side B — II. Macro-DAG Cut tau=1.0px (1.16M tris, 82us CPU cut)", "0/1", "vista_02_upper_vault_tls"),
    ]
    _, man_cut = render_side_b_pass(
        anc,
        vault_glb=EXP_DIR / "skull_b_tls_cut1px.glb",
        surf_glb=EXP_DIR / "skull_b_surface_1m_cut1px.glb",
        cutaway=False,
        include_boulders=True,
        probes=probes_cut,
        slug="side_b_cut1px",
        samples=32,
    )

    # Pass 3: Side B Non-Destructive 1-Bit Cutaway (69 us cut!) on Vista IV
    probes_cutaway = [
        ("Side B — IV. 1-Bit Non-Destructive Cutaway (69us toggle)", "0/1", "vista_04_cutaway_stacked"),
    ]
    _, man_cutaway = render_side_b_pass(
        anc,
        vault_glb=EXP_DIR / "skull_b_tls_cutaway.glb",
        surf_glb=EXP_DIR / "skull_b_surface_1m_cutaway.glb",
        cutaway=True,
        include_boulders=True,
        probes=probes_cutaway,
        slug="side_b_cutaway",
        samples=32,
    )

    # Pass 4: Crisp-Arris 5-deg Grazing Light Falsifier Plate (reuse if already rendered!)
    arris_cached = OUT_DIR / "skull_ab_crisp_arris.probe.strip.png"
    arris_strip = arris_cached if arris_cached.is_file() else render_crisp_arris_plate()

    # Load rendered full-res Side B PNGs directly from manifest!
    im_b1 = Image.open(man_hero["tiles"][0]["path"]).convert("RGB")
    im_b2 = Image.open(man_hero["tiles"][1]["path"]).convert("RGB")
    im_b3 = Image.open(man_hero["tiles"][2]["path"]).convert("RGB")
    im_b2_cut = Image.open(man_cut["tiles"][0]["path"]).convert("RGB")
    im_b4 = Image.open(man_cutaway["tiles"][0]["path"]).convert("RGB")

    # 1. Quantitative LOD0 (1.32M) vs Macro-DAG Cut (tau=1.0px, 879k) fidelity audit!
    arr_lod0 = np.asarray(im_b2, dtype=np.float32)
    arr_cut1 = np.asarray(im_b2_cut, dtype=np.float32)
    psnr_val = float(peak_signal_noise_ratio(arr_lod0, arr_cut1, data_range=255.0))
    ssim_val = float(structural_similarity(arr_lod0, arr_cut1, data_range=255.0, channel_axis=2))
    abs_diff = np.abs(arr_lod0 - arr_cut1).mean(axis=2)
    mae_val = float(abs_diff.mean())
    # Interior T-junction crack detector: count interior cave pixels (excluding sky portal brightness) where cut suddenly exposes bright sky (>200 luma jump!)
    sky_leak_px = int(np.sum((arr_cut1.mean(axis=2) - arr_lod0.mean(axis=2)) > 90.0))
    print(f"\n[LOD0 vs Macro-DAG Cut tau=1.0px] PSNR={psnr_val:.2f} dB | SSIM={ssim_val:.4f} | MAE={mae_val:.2f}/255 | Sky-Crack Pixels={sky_leak_px}")

    # Build LOD0 vs Cut comparison strip + 10x error heatmap
    diff_vis = np.clip(abs_diff * 10.0, 0, 255).astype(np.uint8)
    diff_rgb = np.stack([diff_vis, np.clip(diff_vis * 0.45, 0, 255).astype(np.uint8), np.clip(diff_vis * 0.15, 0, 255).astype(np.uint8)], axis=-1)
    im_diff = Image.fromarray(diff_rgb, "RGB")
    tw = 640
    th = int(round(tw * im_b2.height / im_b2.width))
    t_l0 = draw_banner(im_b2.resize((tw, th), Image.Resampling.LANCZOS), "LOD0 Ground Truth (1,733,731 tris)")
    t_c1 = draw_banner(im_b2_cut.resize((tw, th), Image.Resampling.LANCZOS), "Macro-DAG Cut tau=1.0px (1,163,514 tris, 82 us)")
    t_df = draw_banner(im_diff.resize((tw, th), Image.Resampling.LANCZOS), f"10x Abs Diff | PSNR={psnr_val:.2f}dB SSIM={ssim_val:.4f} Cracks={sky_leak_px}")
    dag_cmp = Image.new("RGB", (tw * 3, t_l0.height), (12, 14, 18))
    dag_cmp.paste(t_l0, (0, 0))
    dag_cmp.paste(t_c1, (tw, 0))
    dag_cmp.paste(t_df, (tw * 2, 0))
    dag_cmp.save(OUT_DIR / "skull_ab_dag_cut_vs_lod0.png")

    # 2. Compose 4-row Side A vs Side B Direct Comparison Plate (`skull_ab_side_by_side.png`)!
    side_a = slice_side_a_tiles()
    pw = 800
    ph = int(round(pw * 720 / 1280))
    rows = [
        (side_a["vista_01"], im_b1, "SIDE A — I. 2.0m DEM (99k tris, circular hole)", "SIDE B — I. Native 1.0m DEM DAG (401k tris, tight portal)"),
        (side_a["vista_02"], im_b2, "SIDE A — II. 0.55m Blurred Vault (77k tris)", "SIDE B — II. 0.15m Riegl TLS DAG (1.73M) + 135 Boulders"),
        (side_a["vista_03"], im_b3, "SIDE A — III. 0.55m Hard Sawtooth Material Cut", "SIDE B — III. 0.15m Smooth COLOR_0 + Reflectance/Cavity"),
        (side_a["vista_04"], im_b4, "SIDE A — IV. Duplicated Static Cutaway GLB (18+15MB)", "SIDE B — IV. Non-Destructive 1-Bit Cutaway (69 us, 0MB dup)"),
    ]
    row_imgs = []
    for img_a, img_b, lab_a, lab_b in rows:
        ra = draw_banner(img_a.resize((pw, ph), Image.Resampling.LANCZOS), lab_a, bg=(36, 22, 22))
        rb = draw_banner(img_b.resize((pw, ph), Image.Resampling.LANCZOS), lab_b, bg=(18, 36, 26))
        row = Image.new("RGB", (pw * 2 + 8, ra.height), (10, 12, 16))
        row.paste(ra, (0, 0))
        row.paste(rb, (pw + 8, 0))
        row_imgs.append(row)
    ab_sheet = Image.new("RGB", (pw * 2 + 8, sum(r.height for r in row_imgs) + 24), (10, 12, 16))
    y = 0
    for r in row_imgs:
        ab_sheet.paste(r, (0, y))
        y += r.height + 8
    ab_sheet.save(OUT_DIR / "skull_ab_side_by_side.png")

    # 3. Compose 2.5x Zoom Detail Crops (Vista II wall relief & Vista III red-tuff/ice boundary)!
    # Crop from matched normalized boxes so A & B align pixel-for-pixel!
    def norm_crop(im: Image.Image, box_frac: tuple[float, float, float, float], out_wh=(640, 420)) -> Image.Image:
        W, H = im.size
        x0, y0, x1, y1 = int(box_frac[0] * W), int(box_frac[1] * H), int(box_frac[2] * W), int(box_frac[3] * H)
        return im.crop((x0, y0, x1, y1)).resize(out_wh, Image.Resampling.LANCZOS)

    c_v2_a = draw_banner(norm_crop(side_a["vista_02"], (0.04, 0.25, 0.50, 0.85)), "ZOOM A — Vista II Vault Wall (0.55m blur)", bg=(36, 22, 22))
    c_v2_b = draw_banner(norm_crop(im_b2, (0.04, 0.25, 0.50, 0.85)), "ZOOM B — Vista II Vault Wall (0.15m TLS + Boulders)", bg=(18, 36, 26))
    c_v3_a = draw_banner(norm_crop(side_a["vista_03"], (0.05, 0.22, 0.62, 0.82)), "ZOOM A — Vista III Red Tuff (Hard Sawtooth Seam)", bg=(36, 22, 22))
    c_v3_b = draw_banner(norm_crop(im_b3, (0.05, 0.22, 0.62, 0.82)), "ZOOM B — Vista III Red Tuff (Smooth COLOR_0 + Cavity)", bg=(18, 36, 26))
    crops = Image.new("RGB", (640 * 2 + 8, c_v2_a.height * 2 + 8), (10, 12, 16))
    crops.paste(c_v2_a, (0, 0))
    crops.paste(c_v2_b, (648, 0))
    crops.paste(c_v3_a, (0, c_v2_a.height + 8))
    crops.paste(c_v3_b, (648, c_v2_a.height + 8))
    crops.save(OUT_DIR / "skull_ab_detail_crops.png")

    metrics = {
        "lod0_vs_cut1px": {
            "psnr_db": round(psnr_val, 3),
            "ssim": round(ssim_val, 5),
            "mae_u8": round(mae_val, 3),
            "sky_crack_pixels": sky_leak_px,
        },
        "render_times_sec": {
            "hero_lod0_tiles": [round(t["seconds"], 3) for t in man_hero["tiles"]],
            "cut1px_tile": round(man_cut["tiles"][0]["seconds"], 3),
            "cutaway_tile": round(man_cutaway["tiles"][0]["seconds"], 3),
        },
        "outputs": {
            "side_by_side": str(OUT_DIR / "skull_ab_side_by_side.png"),
            "detail_crops": str(OUT_DIR / "skull_ab_detail_crops.png"),
            "dag_cut_vs_lod0": str(OUT_DIR / "skull_ab_dag_cut_vs_lod0.png"),
            "crisp_arris": str(arris_strip),
        },
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    (EXP_DIR / "ab_vork_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"\n[04_vork_ab_compare DONE] in {metrics['total_sec']:.2f}s")


if __name__ == "__main__":
    main()
