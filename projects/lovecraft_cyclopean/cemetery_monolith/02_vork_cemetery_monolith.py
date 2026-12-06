#!/usr/bin/env python3
"""Stage 2 & 3 — VORK 0.6+ Ray-Traced OpenPBR Lookdev & 12-fps-on-Twos Rising Stop-Motion Shot:
Lovecraftian Monolith Rising Out of a New England Cemetery at Night.

Mounts all 5 strict-manifold Forma 0.4+ GLBs (`stage1_forma/anchors.json`), adds an undulating
vertex-painted mossy New England hillside ground mesh, Poisson-spaced starry night sky + pale moon,
warm 1950K wrought-iron gate lanterns (dual-emitter mesh + inverse-square point lights), eldritch
subterranean chasm uplights (R'lyeh sea-green + Witch-House violet), cool silvery moonlight, and a
GPU Slang stratified graveyard ground-mist compositor.

Usage:
  python3 02_vork_cemetery_monolith.py --probe        # CPU preflights + 4-vista std/final lookdev strip
  python3 02_vork_cemetery_monolith.py --render-clip  # 48-frame (4.0s @ 12fps) rising monolith clip + MP4
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F  # noqa: E402
import vgm_core.vork_engine as V  # noqa: E402

PROJ = Path(__file__).resolve().parent
FORMA_DIR = PROJ / "stage1_forma"
OUT_DIR = PROJ / "stage2_vork"

FPS = 12
NUM_FRAMES = 48  # 4.0s @ 12 fps on twos


def _build_cemetery_terrain_mesh(
    size: float = 160.0, n: int = 96
) -> tuple[np.ndarray, np.ndarray]:
    """Gently undulating New England graveyard hillside (flat around z=0 cemetery core, rolling hills behind)."""
    xs = np.linspace(-size * 0.5, size * 0.5, n, dtype=np.float32)
    ys = np.linspace(-size * 0.5, size * 0.5, n, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    r_center = np.hypot(xx, yy)
    # Keep central cemetery core (r < 16m) gently micro-textured near z=0 so headstones/fence sit flush
    core_mask = np.clip((r_center - 15.0) / 14.0, 0.0, 1.0)
    # Subtle micro-undulation inside graveyard (+/- 0.04m)
    micro = 0.035 * np.sin(xx * 0.55) * np.cos(yy * 0.48) + 0.02 * np.sin(xx * 1.3 - yy * 0.9)
    # Gentle New England ridge rising softly behind the treeline (+Y > 34m) — never tall smooth dunes!
    bg_hill = np.clip((yy - 32.0) / 36.0, 0.0, 1.5) ** 1.35 * (
        2.8 + 1.4 * np.sin(xx * 0.08 + 0.6) + 0.9 * np.cos(xx * 0.17)
    )
    side_roll = core_mask * (0.75 * np.sin(xx * 0.09) * np.cos(yy * 0.07))
    # Slight sunken earth crater directly under the monolith rupture (r < 3.6m)
    crater = -0.32 * np.exp(-((r_center / 2.6) ** 2))
    zz = micro * (1.0 - 0.8 * np.exp(-((r_center / 4.0) ** 2))) + bg_hill + side_roll + crater

    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1).astype(np.float32)
    tris: list[tuple[int, int, int]] = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = (i + 1) * n + j
            c = (i + 1) * n + (j + 1)
            d = i * n + (j + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))
    return verts, np.asarray(tris, dtype=np.uint32)


def _cemetery_ground_vcol(verts_bl: np.ndarray) -> np.ndarray:
    """Per-vertex deep dark damp New England midnight moss & soil (high contrast against warm lanterns & eldritch rift)."""
    x = verts_bl[:, 0]
    y = verts_bl[:, 1]
    r = np.hypot(x, y)
    # Deep damp midnight moss & humus patches (never pale snow!)
    patch = 0.5 + 0.5 * (np.sin(x * 0.42 + 0.4) * np.cos(y * 0.46 - 0.3) * 0.6 + np.sin(x * 1.4 - y * 1.1) * 0.4)
    col = np.zeros((len(verts_bl), 3), dtype=np.float32)
    col[:, 0] = 0.055 + 0.045 * patch
    col[:, 1] = 0.085 + 0.060 * patch
    col[:, 2] = 0.068 + 0.042 * patch
    # Dark churned earth halo around the monolith rift (r < 6.0m)
    rift_t = np.exp(-((r / 4.8) ** 2))
    col[:, 0] = col[:, 0] * (1.0 - 0.55 * rift_t) + 0.04 * rift_t
    col[:, 1] = col[:, 1] * (1.0 - 0.45 * rift_t) + 0.06 * rift_t
    col[:, 2] = col[:, 2] * (1.0 - 0.35 * rift_t) + 0.05 * rift_t
    return np.clip(col, 0.025, 0.40)


def _icosphere_mesh(radius: float = 1.0, lat: int = 10, lon: int = 16) -> tuple[np.ndarray, np.ndarray]:
    verts: list[tuple[float, float, float]] = [(0.0, 0.0, radius)]
    for i in range(1, lat):
        phi = math.pi * i / lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(lon):
            th = 2.0 * math.pi * j / lon
            verts.append((radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp))
    verts.append((0.0, 0.0, -radius))
    tris: list[tuple[int, int, int]] = []
    # Top cap
    for j in range(lon):
        tris.append((0, 1 + j, 1 + (j + 1) % lon))
    # Middle bands
    for i in range(lat - 2):
        row0 = 1 + i * lon
        row1 = 1 + (i + 1) * lon
        for j in range(lon):
            jn = (j + 1) % lon
            tris.append((row0 + j, row1 + j, row1 + jn))
            tris.append((row0 + j, row1 + jn, row0 + jn))
    # Bottom cap
    bot = len(verts) - 1
    last_row = 1 + (lat - 2) * lon
    for j in range(lon):
        tris.append((bot, last_row + (j + 1) % lon, last_row + j))
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.uint32)


def _add_poisson_night_sky(b: V.VorkSceneBuilder) -> None:
    """Pale full moon disc + Poisson-spaced night stars (min_dist >= 0.40 normalized sky units per AGENTS.md)."""
    b.mats.emissive("v_moon_disc", "#dce8f8", luminance=7.5, rough=0.40)
    b.mats.emissive("v_star_bright", "#d8e6ff", luminance=14.0, rough=0.20)
    b.mats.emissive("v_star_soft", "#9eb8dc", luminance=6.5, rough=0.25)

    mv, mt = _icosphere_mesh(radius=3.2, lat=12, lon=20)
    b.add_mesh("pale_moon", mv, mt, "v_moon_disc", loc_bl=(-14.5, 76.0, 26.5), paint_vcol=False)

    # Poisson-disc sky stars (normalized angular grid with min_dist >= 0.42 in 0..10 sky grid)
    rng = np.random.default_rng(1926)  # Year Call of Cthulhu was written!
    stars: list[tuple[float, float]] = []
    for _ in range(900):
        u = float(rng.uniform(0.0, 10.0))
        v = float(rng.uniform(0.0, 4.5))
        if all(math.hypot(u - sx, v - sy) >= 0.55 for sx, sy in stars):
            stars.append((u, v))
            if len(stars) >= 48:
                break

    sv, st = _icosphere_mesh(radius=0.14, lat=5, lon=8)
    for idx, (u, v) in enumerate(stars):
        sx = -42.0 + (u / 10.0) * 84.0
        sy = 78.0 + 6.0 * math.sin(idx)
        sz = 13.0 + (v / 4.5) * 32.0
        # Keep clear of moon halo
        if math.hypot(sx - (-14.5), sz - 26.5) < 6.5:
            continue
        b.add_mesh(
            f"night_star_{idx}",
            sv * (1.25 if idx % 4 == 0 else 0.78),
            st,
            "v_star_bright" if idx % 4 == 0 else "v_star_soft",
            loc_bl=(sx, sy, sz),
            paint_vcol=False,
        )


def build_scene(with_animation: bool = True) -> tuple[V.VorkSceneBuilder, dict[str, Any], Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors.json")

    b = V.VorkSceneBuilder(width=1280, height=720)

    # ------------------------------------------------------------------
    # OpenPBR Night Cemetery + Wet R'lyeh Monolith Material Palette
    # (All Forma GLB overrides use use_vcol=False!)
    # ------------------------------------------------------------------
    b.mats.leather("v_basalt_wet",      "#1b2830", rough=0.46, coat=0.34, use_vcol=False)
    b.mats.leather("v_rlyeh_green",     "#1c5244", rough=0.38, coat=0.42, use_vcol=False)
    b.mats.leather("v_soapstone_elder", "#2b453e", rough=0.56, coat=0.18, use_vcol=False)
    b.mats.metal("v_bronze_eldritch",   "#688456", rough=0.32, metal=0.84, use_vcol=False)
    b.mats.metal("v_gold_cartouche",    "#d4ae4c", rough=0.26, metal=0.88, use_vcol=False)
    # Dual-emitter clamped glow meshes (rich chromaticity without whiteout; point lights carry real bounce!)
    b.mats.dual_emitter_mesh("v_eldritch_teal", "#2be8b8", luminance=2.2, max_luminance=3.0, rough=0.18)
    b.mats.dual_emitter_mesh("v_witch_violet",  "#8e54ff", luminance=2.1, max_luminance=2.8, rough=0.18)
    b.mats.dual_emitter_mesh("v_lantern_amber", "#ffb648", luminance=2.4, max_luminance=3.2, rough=0.14)
    b.mats.dual_emitter_mesh("v_lancet_glow",   "#e59d3c", luminance=2.1, max_luminance=3.0, rough=0.22)

    # Dry weathered New England stone, slate, rusted iron, dead bark (rough >= 0.78 for strong contrast vs wet R'lyeh!)
    b.mats.leather("v_slate_dark",      "#333e48", rough=0.82, coat=0.04, use_vcol=False)
    b.mats.leather("v_granite_old",     "#646d6e", rough=0.86, coat=0.02, use_vcol=False)
    b.mats.leather("v_granite_moss",    "#435248", rough=0.88, coat=0.02, use_vcol=False)
    b.mats.leather("v_soil_dark",       "#24201b", rough=0.94, coat=0.00, use_vcol=False)
    b.mats.metal("v_iron_rust",         "#342d2a", rough=0.54, metal=0.78, use_vcol=False)
    b.mats.leather("v_bark_dead",       "#28221e", rough=0.92, coat=0.00, use_vcol=False)
    b.mats.leather("v_church_stone",    "#343c44", rough=0.86, coat=0.02, use_vcol=False)
    b.mats.leather("v_church_roof",     "#1e252e", rough=0.76, coat=0.05, use_vcol=False)
    b.mats.leather("v_void_dark",       "#070a0d", rough=0.96, coat=0.00, use_vcol=False)

    # Vertex-colored dark damp graveyard terrain material
    b.mats.leather("v_cemetery_ground", "#4c5c50", rough=0.92, coat=0.02, use_vcol=True)

    all_overrides = {
        "cm_basalt_wet":      "v_basalt_wet",
        "cm_rlyeh_green":     "v_rlyeh_green",
        "cm_soapstone_elder": "v_soapstone_elder",
        "cm_bronze_eldritch": "v_bronze_eldritch",
        "cm_gold_cartouche":  "v_gold_cartouche",
        "cm_eldritch_teal":   "v_eldritch_teal",
        "cm_witch_violet":    "v_witch_violet",
        "cm_slate_dark":      "v_slate_dark",
        "cm_granite_old":     "v_granite_old",
        "cm_granite_moss":    "v_granite_moss",
        "cm_soil_dark":       "v_soil_dark",
        "cm_iron_rust":       "v_iron_rust",
        "cm_lantern_amber":   "v_lantern_amber",
        "cm_bark_dead":       "v_bark_dead",
        "cm_church_stone":    "v_church_stone",
        "cm_church_roof":     "v_church_roof",
        "cm_lancet_glow":     "v_lancet_glow",
        "cm_void_dark":       "v_void_dark",
    }
    module_glbs = [Path(minfo["glb"]) for minfo in anc["modules"].values()]
    F.validate_forma_material_overrides(module_glbs, all_overrides)

    # Undulating mossy New England graveyard terrain + moon & Poisson stars
    gverts, gtris = _build_cemetery_terrain_mesh(size=180.0, n=96)
    b.add_mesh("cemetery_ground", gverts, gtris, "v_cemetery_ground", paint_vcol=True, vcol_fn=_cemetery_ground_vcol)
    _add_poisson_night_sky(b)

    # Mount Hero Monolith inside an animated stop-motion rig pivot!
    b.pivot("monolith_rig", loc_bl=(0.0, 0.0, 0.0))
    for mod_name, minfo in anc["modules"].items():
        glb = Path(minfo["glb"])
        F.mount_forma_in_vork(
            b,
            mod_name,
            glb,
            materials=all_overrides,
            allow_unused_overrides=True,
            loc_bl=tuple(minfo["offset_forma"]),
            parent="monolith_rig" if mod_name == "hero_monolith" else None,
        )

    # ------------------------------------------------------------------
    # Chiaroscuro Night Lighting Architecture
    # (Cool silvery moonlight + Warm 1950K gate lanterns + Eldritch rift uplight)
    # ------------------------------------------------------------------
    b.add_env_light("midnight_sky_ambient", "#152336", energy=0.55)
    # Cold silvery-blue raking moonlight coming from upper-left/rear-left (aligned toward pale moon!)
    b.add_sun_light("moonlight_key", (-42.0, 38.0, 34.0), (0.0, -2.0, 3.0), color_hex="#9dc0eb", energy=2.8, angle=0.032)
    # Soft front-right cool night fill so tombstones and portal carvings never crush to pure black
    b.add_sun_light("night_fill", (28.0, -34.0, 18.0), (0.0, 0.0, 4.0), color_hex="#5c7fa6", energy=0.72, angle=0.18)

    # Warm 1950K New England wrought-iron gate lanterns (warm amber foreground key contrasting cold moonlight!)
    for li, lx in enumerate((-2.45, 2.45)):
        b.add_point_light(
            f"lantern_light_{li}",
            (lx, -13.2, 2.68),
            color_hex="#ff9f3c",
            reach_m=11.5,
            target_irradiance=6.2,
            radius=0.18,
        )

    # Eldritch subterranean chasm uplights (R'lyeh teal + Witch-House violet — clear of door geometry!)
    b.add_point_light("rift_uplight_front", (-0.15, -3.35, 0.72), color_hex="#28f2be", reach_m=15.0, target_irradiance=8.2, radius=0.45)
    b.add_point_light("rift_uplight_rear",  ( 0.85,  3.15, 0.85), color_hex="#24e8b4", reach_m=13.5, target_irradiance=6.8, radius=0.45)
    b.add_point_light("portal_violet_glow", (-0.22, -3.15, 2.75), color_hex="#9c68ff", reach_m=9.0,  target_irradiance=5.8, radius=0.22)
    b.add_point_light("crown_violet_aura",  (-1.05, -0.55, 11.9), color_hex="#a674ff", reach_m=10.5, target_irradiance=7.2, radius=0.40)

    # Subtle moonlit accent grazing the Hyde granite vault door on mid-left (now angled +28 deg toward camera!)
    b.add_point_light("vault_moon_graze", (-6.8, -1.6, 2.8), color_hex="#92b6e6", reach_m=9.5, target_irradiance=3.8, radius=1.0)

    # ------------------------------------------------------------------
    # GPU Slang Stratified Ground Mist Compositor (hugging tombstones, clear spire & moon!)
    # ------------------------------------------------------------------
    b.install_stratified_floor_mist_compositor(
        floor_mist_hex="#182f3c",
        upper_mist_hex="#08101c",
        mist_start=6.0,
        mist_end=64.0,
        floor_mist_strength=0.42,
        upper_mist_strength=0.06,
        cam_eye_z=1.80,
        cam_pitch_deg=12.0,
        vfov_deg=48.0,
        floor_z=0.0,
        scale_height_m=2.1,
        vignette=0.18,
    )

    # ------------------------------------------------------------------
    # Cameras (Hero Animated Gate Shot via animate_camera_lookat + Close-Up + Vault Macro + Overview)
    # ------------------------------------------------------------------
    if not with_animation:
        b.add_camera("cam_hero_gate", (-0.55, -20.5, 1.80), (-0.15, 0.0, 5.8), lens_mm=20.5)
    b.add_camera("cam_portal_closeup", (-1.85, -8.2, 3.05), (-0.22, -1.9, 3.45), lens_mm=34.0)
    b.add_camera("cam_vault_lantern", (-4.2, -9.2, 2.05), (-8.4, 2.0, 1.95), lens_mm=32.0)
    b.add_camera("cam_overview", (16.5, -21.5, 13.5), (-0.5, 1.5, 4.2), lens_mm=24.0)

    # ------------------------------------------------------------------
    # 12-fps-on-Twos Stop-Motion Rising Monolith Animation (48 frames = 4.0s)
    # Frame 0..38: heavy stepped eruption from z=-4.8m -> z=0.0m with seismic shudder
    # Frame 39..47: settled colossal silhouette hold at z=0.0m
    # ------------------------------------------------------------------
    rec = V.StepTrackRecorder(fps_render=FPS)
    cam_eyes: list[tuple[float, float, float]] = []
    cam_targets: list[tuple[float, float, float]] = []
    for f in range(NUM_FRAMES):
        u = min(1.0, f / 38.0)
        # Heavy tectonic ease-out with subtle stepped resistance pauses (classic Harryhausen stop-motion weight!)
        eased = 1.0 - (1.0 - u) ** 2.15 + 0.018 * math.sin(u * math.pi * 6.0) * (1.0 - u)
        z_rise = -4.85 * (1.0 - eased)
        shudder = (1.0 - u) * (1.0 if u > 0.02 else 0.0)
        jx = 0.045 * shudder * math.sin(f * 2.3)
        jy = 0.035 * shudder * math.cos(f * 1.9)
        rz_grind = -7.5 * (1.0 - eased) + 0.55 * shudder * math.sin(f * 2.7)
        rx_rock = 0.65 * shudder * math.sin(f * 1.7)
        ry_rock = 0.55 * shudder * math.cos(f * 2.1)

        rec.translation("monolith_rig", f, (jx, jy, z_rise))
        rec.rotation_deg("monolith_rig", f, (rx_rock, ry_rock, rz_grind))

        # Slow dramatic low-angle camera push-in keeping BOTH iron gate lanterns & full monolith crown framed!
        cu = f / max(1, NUM_FRAMES - 1)
        cam_eyes.append((-0.55 + 0.25 * cu, -21.2 + 2.4 * cu, 1.78 + 0.18 * cu))
        cam_targets.append((-0.15, 0.0, 4.4 + 1.95 * eased))

    if with_animation:
        b.animate_camera_lookat("cam_hero_gate", cam_eyes, cam_targets, fps=FPS, lens_mm=20.5, interpolation="STEP")
        b.animation.append(rec.compile_layer("monolith_eruption_12fps", interpolation="STEP"))

    doc = b.build_scene_dict(
        "cam_hero_gate",
        exposure=0.25,
        agx_look="medium_high_contrast",
        bg_hex="#08101c",
        duration=NUM_FRAMES / FPS,
        fps=FPS,
    )

    scene_json = b.write_packed(doc, OUT_DIR, "cemetery_monolith")
    return b, doc, scene_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="Run CPU preflights + 4-vista std/final lookdev probe strip")
    ap.add_argument("--render-clip", action="store_true", help="Render 48-frame 12-fps-on-twos rising monolith burst + MP4")
    ap.add_argument("--samples", type=int, default=32, help="Samples per pixel for std/final")
    args = ap.parse_args()
    if not args.probe and not args.render_clip:
        args.probe = True

    t0 = time.perf_counter()
    b, doc, scene_json = build_scene(with_animation=True)

    # Mandatory CPU Preflight Gates BEFORE GPU rendering!
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    if not chk.get("ok", True):
        raise RuntimeError(f"vork_check failed: {chk}")

    aud = V.audit_vork_framing(scene_json, ["hero_monolith", "earth_rupture"], camera="cam_hero_gate", times=["42/12"], min_inside=0.85)
    print(f"[framing audit cam_hero_gate @ 42/12] ok={aud.get('ok')} violations={len(aud.get('violations', []))}")
    if aud.get("violations"):
        print("  framing details:", aud["violations"])

    if args.probe:
        probes = [
            ("I. Hero Gate Vista (Fully Risen, t=42/12)", "42/12", "cam_hero_gate"),
            ("II. Mid-Eruption Heave (t=14/12)", "14/12", "cam_hero_gate"),
            ("III. Close-Up: R'lyeh Portal & Cartouche", "42/12", "cam_portal_closeup"),
            ("IV. Elevated Cemetery & Hyde Vault Overview", "42/12", "cam_overview"),
        ]
        strip_path = V.run_vork_probes(
            b, doc, probes, OUT_DIR,
            slug="cemetery_monolith_probe", profile="std/final", samples=args.samples, cols=2,
        )
        print(f"Lookdev probe strip complete in {time.perf_counter() - t0:.2f}s -> {strip_path}")

    if args.render_clip:
        res = V.render_vork_burst(
            b, doc, OUT_DIR / "clip_12fps",
            slug="monolith_rising_12fps",
            num_frames=NUM_FRAMES,
            fps_render=FPS,
            profile="std/final",
            samples=args.samples,
            strip_count=8,
        )
        frames_dir = OUT_DIR / "clip_12fps"
        mp4_path = OUT_DIR / "monolith_rising_12fps.mp4"
        cmd = [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(frames_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-r", "24",
            str(mp4_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"12-fps rising clip complete in {time.perf_counter() - t0:.2f}s -> {mp4_path}")
        print("Burst result:", res)


if __name__ == "__main__":
    main()
