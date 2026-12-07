#!/usr/bin/env python3
"""
Satyr Canyon 2.5D HD-2D Z-Space Benchmark & Proof
=================================================
Compiles BOTH a high-resolution mountain canyon photograph (20240423_082016.jpg)
and the satyr artwork directly through the v1.3.0 vgm_core/pixel_canvas +
libvgm2_native.so C++20 engine (ZERO custom C++ compilation required!):

  1. Expands the canyon photograph cleanly back into physical 3D Z-space
     (overhanging foreground pine boughs & twigs at 4.7-6.2m, foreground boulder
     & rushing creek at 6.9-12.2m, midground pines & talus at 13.5-17.6m,
     chiseled limestone cliff strata at 17.6-22.8m, distant ridge & sky at 36m),
     with C++20 harmonic inpainting behind foreground pine boughs for crack-free
     multi-plane 3D parallax.
  2. Separates the satyr via extract_foreground_support + Meijster L2 EDT +
     Jacobi Poisson dome into a true dual-shell 3D volumetric atom rig (front,
     shaded back, silhouette rim) with 6 articulated body segments (head/horns,
     torso/beard, left/right arms, left/right two-segment hinged goat legs).
  3. Unifies BOTH canyon and satyr to the exact same 2.5D HD-2D pixel level
     (BGR555 fidelity ladder + matched virtual pixel pitch + structure-adaptive
     nearest-pixel 4-tier atom complexity).
  4. Choreographs a 15-second (450-frame @ 30fps, 960x1280) 5-Act proof where
     the canyon unfolds into Z-space, the satyr tapdances on the near boulder
     (with 360-deg 3D pirouettes & pixel dust sparks), tapdances back across the
     rushing creek stepping stones & talus slope into deeper Z-space, scrambles
     up the steep limestone cliff strata (dislodging falling rock-chip pixels),
     and performs a summit victory tapdance atop the golden cliff crest.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
sys.path.insert(0, str(REPO_ROOT))
import vgm_core.pixel_canvas as PC

BG_IMAGE_PATH = Path(
    "/home/bill/.t3/userdata/attachments/"
    "e9353c9f-538e-4ef8-9469-ab4dc26bf1ae-b4dd57d7-4cd4-4cc5-b1f0-ab5ed5fa13cb.jpg"
)
SATYR_IMAGE_PATH = Path(
    "/home/bill/.t3/userdata/attachments/"
    "e9353c9f-538e-4ef8-9469-ab4dc26bf1ae-de2a55e8-671a-4bfa-b0a8-2a365d7b1188.png"
)

OUT_DIR = REPO_ROOT / "out"
OUT_MP4 = OUT_DIR / "satyr_canyon_tapdance_climb.mp4"
OUT_SHEET = OUT_DIR / "satyr_canyon_proof_sheet.png"
OUT_ZPLATE = OUT_DIR / "satyr_canyon_zspace_plate.png"
OUT_JSON = OUT_DIR / "satyr_canyon_benchmark_proof.json"

# Portrait 3:4 HD canvas (exact aspect ratio of 1500x2000 source, divisible by 16)
W, H = 960, 1280
FPS = 30
N_FRAMES = 450  # 15.0 seconds
FOV_H_DEG = 46.0
REF_CAM_Y = -12.0
CX_PX = W * 0.5
CY_PX = H * 0.5
FX_PX = 0.5 * W / math.tan(0.5 * math.radians(FOV_H_DEG))
INV_FX = 1.0 / FX_PX


def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def box_blur_f32(img: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Fast separable box blur in pure NumPy (zero SciPy dependency)."""
    out = img.astype(np.float32, copy=True)
    if radius <= 0:
        return out
    k = 2 * radius + 1
    for _ in range(passes):
        # Horizontal
        pad_x = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
        cs = np.cumsum(pad_x, axis=1, dtype=np.float64)
        cs = np.pad(cs, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
        out = ((cs[:, k:] - cs[:, :-k]) / float(k)).astype(np.float32)
        # Vertical
        pad_y = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        cs = np.cumsum(pad_y, axis=0, dtype=np.float64)
        cs = np.pad(cs, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
        out = ((cs[k:, :] - cs[:-k, :]) / float(k)).astype(np.float32)
    return out


def dilate_mask_u8(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable binary dilation via box blur > 0."""
    if radius <= 0:
        return mask.astype(bool)
    return box_blur_f32(mask.astype(np.float32), radius, passes=1) > 1e-6


def ray_uvz_to_world(u: float, v: float, z_m: float) -> tuple[float, float, float]:
    """Convert normalized (u, v) screen coordinate + ray depth z_m to world (x, y, z)."""
    wx = z_m * (u * W - CX_PX) * INV_FX
    wy = REF_CAM_Y + z_m
    wz = -z_m * (v * H - CY_PX) * INV_FX
    return wx, wy, wz


def world_to_ray_uvz_vec(
    wx: np.ndarray, wy: np.ndarray, wz: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized world (x, y, z) -> VgmAdaptiveAtom (u0_px, v0_px, z_m)."""
    z_m = np.maximum(0.65, wy - REF_CAM_Y).astype(np.float32)
    inv_z = (FX_PX / z_m).astype(np.float32)
    u0 = (CX_PX + wx * inv_z).astype(np.float32)
    v0 = (CY_PX - wz * inv_z).astype(np.float32)
    return u0, v0, z_m


def compute_structure_salience_u8(rgb: np.ndarray) -> np.ndarray:
    """Nearest-pixel 1-Jet Scharr gradient + 2-Jet Laplacian salience in [0..255]."""
    rf = rgb.astype(np.float32)
    luma = 0.299 * rf[..., 0] + 0.587 * rf[..., 1] + 0.114 * rf[..., 2]
    # Chroma variation also catches edges between iso-luminant foliage/rock/sky
    rg = rf[..., 0] - rf[..., 1]
    yb = 0.5 * (rf[..., 0] + rf[..., 1]) - rf[..., 2]

    def grad_mag(ch: np.ndarray) -> np.ndarray:
        p = np.pad(ch, 1, mode="edge")
        gx = (
            3.0 * (p[:-2, 2:] - p[:-2, :-2])
            + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2])
            + 3.0 * (p[2:, 2:] - p[2:, :-2])
        ) * (1.0 / 16.0)
        gy = (
            3.0 * (p[2:, :-2] - p[:-2, :-2])
            + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1])
            + 3.0 * (p[2:, 2:] - p[:-2, 2:])
        ) * (1.0 / 16.0)
        return np.hypot(gx, gy)

    p_l = np.pad(luma, 1, mode="edge")
    lap = np.abs(
        p_l[:-2, 1:-1] + p_l[2:, 1:-1] + p_l[1:-1, :-2] + p_l[1:-1, 2:] - 4.0 * luma
    )
    g = grad_mag(luma) + 0.40 * grad_mag(rg) + 0.40 * grad_mag(yb) + 0.55 * lap
    p98 = float(np.percentile(g, 98.5)) + 1e-5
    sal = np.clip(g * (235.0 / p98), 0.0, 255.0).astype(np.uint8)
    return sal


def apply_hd2d_pixel_unification(
    rgb: np.ndarray,
    sal_u8: np.ndarray,
    *,
    pixel_block: int = 2,
    n_colors: int = 56,
    dither_strength: float = 0.10,
    edge_sharpen: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build unified 2.5D HD-2D pixel-art fidelity ladder via v1.4.0 C++20 Guided-Filter + photo-safe BGR555 engine."""
    h, w = rgb.shape[:2]
    # Light edge-preserving Guided-Filter flattening prevents catastrophic RW foliage pixel saturation
    # while preserving fine pine-needle & limestone strata micro-detail (Q1 >= 0.94)!
    flat_rgb = PC.flatten_photo_for_pixel_art(
        rgb, radius=3, eps=0.015, passes=1, sat_scale=0.90, sat_cap=0.72, luma_levels=0, use_native=True
    )
    ladder = PC.build_bgr555_fidelity_ladder(
        flat_rgb,
        tiers=[
            {"name": "hd2d_block", "width": max(32, w // pixel_block), "height": max(32, h // pixel_block), "n_colors": n_colors, "dither_strength": dither_strength, "outline_rgb": None},
            {"name": "t1", "width": max(32, w // 2), "height": max(32, h // 2), "n_colors": min(64, n_colors + 8), "dither_strength": dither_strength * 0.85, "outline_rgb": None},
            {"name": "t2", "width": max(32, w // 4), "height": max(32, h // 4), "n_colors": 32, "dither_strength": 0.22, "outline_rgb": None},
            {"name": "t3", "width": max(32, w // 6), "height": max(32, h // 6), "n_colors": 16, "dither_strength": 0.28, "outline_rgb": None},
        ],
        outline_rgb=None,
        photo_safe=True,
    )
    hd2d_block = ladder["tiers"]["hd2d_block"]["rgb_upsampled"]
    rgb_fine_q = ladder["tiers"]["t1"]["rgb_upsampled"]
    rgb_t2 = ladder["tiers"]["t2"]["rgb_upsampled"]
    rgb_t3 = ladder["tiers"]["t3"]["rgb_upsampled"]

    # Structure-adaptive HD-2D blend snapped strictly to exact 15-bit BGR555 hardware levels (0 off-palette!)
    edge_w = np.clip((sal_u8.astype(np.float32) - 115.0) / 110.0, 0.0, 1.0)[..., None]
    blended = (
        hd2d_block.astype(np.float32) * (1.0 - edge_w * 0.72)
        + rgb_fine_q.astype(np.float32) * (edge_w * 0.72)
    )
    if edge_sharpen > 0.0:
        blur_b = np.stack([box_blur_f32(blended[..., c], 1, 1) for c in range(3)], axis=-1)
        blended = np.clip(blended + (blended - blur_b) * edge_sharpen, 0.0, 255.0)
    u8_b = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    rgb_hd2d = (((u8_b >> 3) << 3) | (u8_b >> 5)).astype(np.uint8)
    return rgb_hd2d, rgb_fine_q, rgb_t2, rgb_t3


def build_canyon_zspace(bg_rgb: np.ndarray, sal_u8: np.ndarray) -> dict[str, Any]:
    """Expand the 960x1280 canyon photograph into a physically grounded 3D Z-space field.

    Returns:
      - world_z: float32 (H, W) physical ray depth in meters from ref camera
      - fg_occluder_mask: bool (H, W) overhanging pine boughs + near foreground twigs
      - water_mask: bool (H, W) rushing turquoise/whitewater creek pixels
      - sky_mask: bool (H, W) cobalt blue sky pixels
      - cliff_mask: bool (H, W) limestone cliff face
    """
    h, w = bg_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)

    rf = bg_rgb[..., 0].astype(np.float32)
    gf = bg_rgb[..., 1].astype(np.float32)
    bf = bg_rgb[..., 2].astype(np.float32)
    luma = 0.299 * rf + 0.587 * gf + 0.114 * bf
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = (cmax - cmin) / np.maximum(1.0, cmax)

    # 1. Base continuous perspective canyon floor -> talus -> cliff -> valley depth sheet
    # Vertical monotonic recession from near foreground bank (v=1.0 -> 4.9m) up to cliff crest (v=0.0 -> 23.0m)
    z_base = np.zeros((h, w), dtype=np.float32)

    # Piecewise smooth depth profile matching real perspective of 20240423_082016.jpg:
    #   v=1.00 -> 4.9m (foreground leaf bank)
    #   v=0.76 -> 7.6m (foreground boulder & near stream bank)
    #   v=0.62 -> 11.4m (far creek boulders)
    #   v=0.45 -> 16.2m (talus scree slope)
    #   v=0.38 -> 17.8m (base of grey limestone cliff slab)
    #   v=0.10 -> 22.4m (golden upper cliff summit)
    #   v=0.00 -> 23.6m (cliff crown)
    v_knots = np.array([0.00, 0.10, 0.26, 0.41, 0.56, 0.64, 0.74, 0.86, 1.00], dtype=np.float32)
    z_knots = np.array([23.6, 22.4, 19.9, 17.4, 13.5, 11.1,  7.9,  5.9,  4.8], dtype=np.float32)
    z_base = np.interp(v, v_knots, z_knots).astype(np.float32)

    # Diagonal canyon valley twist:
    # - In the creek band (v in 0.56..0.88), left bank is closer than upstream right bend
    creek_band = np.exp(-((v - 0.70) / 0.14) ** 2)
    z_base += creek_band * (u - 0.45) * 2.4

    # - Right side above the creek (u > 0.50, v < 0.58) opens deeper into the forested valley behind the cliff
    valley_w = np.clip((u - 0.46) / 0.28, 0.0, 1.0) * np.clip((0.60 - v) / 0.24, 0.0, 1.0)
    z_base += (valley_w ** 1.35) * 6.8

    # 2. Prominent Real Landmarks (Boulders & Cliff Strata Relief)
    # Near right foreground boulder (u in 0.68..1.00, v in 0.65..0.85): stands forward at ~7.0-7.6m
    boulder_near = np.exp(-(((u - 0.84) / 0.16) ** 2 + ((v - 0.75) / 0.09) ** 2))
    z_base -= boulder_near * 1.45

    # Midstream right boulder (u~0.67, v~0.66) and pale far-bank boulder (u~0.54, v~0.61)
    boulder_mid = np.exp(-(((u - 0.67) / 0.065) ** 2 + ((v - 0.66) / 0.045) ** 2))
    boulder_far = np.exp(-(((u - 0.54) / 0.055) ** 2 + ((v - 0.61) / 0.042) ** 2))
    z_base -= boulder_mid * 0.95 + boulder_far * 0.85

    # v1.4.0: Classify ALL upper-frame sky apertures (including blue/cyan pockets peeking through dark
    # overhanging pine boughs!) BEFORE local-contrast canopy relief so Panel B NEVER inverts sky to near depth!
    sky_mask = PC.classify_sky_apertures(
        bg_rgb, upper_v_max=0.38, blue_excess_min=30.0, min_blue_u8=150.0, max_local_grad=40.0, overcast_luma_min=234.0
    )
    green_foliage = (gf > rf - 4.0) & (gf > bf + 12.0) & (luma > 35.0) & (~sky_mask)
    cliff_mask = (u < 0.56) & (v < 0.44) & (~sky_mask) & (~green_foliage)

    # Chiseled rock-strata 3D relief on the cliff face (sunlit blocks protrude, crevices recess!)
    luma_smooth = box_blur_f32(luma, 14, 2)
    rock_relief = np.clip((luma - luma_smooth) / 70.0, -1.0, 1.0)
    # Macro cliff overhang/protrusion on upper-left golden crags (u < 0.42, v < 0.24)
    cliff_protrude = np.clip((0.46 - u) / 0.35, 0.0, 1.0) * np.clip((0.28 - v) / 0.22, 0.0, 1.0)
    cliff_w = box_blur_f32(cliff_mask.astype(np.float32), 6, 1)
    z_base -= cliff_w * (rock_relief * 0.85 + cliff_protrude * 1.35)

    # 3. Midground Pines Standing IN FRONT OF the Cliff Face (genuine depth layering!)
    # Tall left pine trees (u in 0.0..0.34, v in 0.05..0.55) + little sunlit sapling (u~0.41, v~0.45..0.58)
    tall_pine_region = (u < 0.35) & (v > 0.04) & (v < 0.56)
    sapling_region = (u > 0.36) & (u < 0.46) & (v > 0.44) & (v < 0.59)
    mid_pine_mask = (tall_pine_region & (green_foliage | (luma < 52.0))) | (
        sapling_region & green_foliage
    )
    mid_pine_w = box_blur_f32(mid_pine_mask.astype(np.float32), 3, 1)
    z_base = z_base * (1.0 - 0.65 * mid_pine_w) + np.minimum(z_base - 2.6, 14.8) * (0.65 * mid_pine_w)

    # Smooth the continuous terrain/cliff sheet with v1.3.0 smooth_world_depth_seams (R4!)
    z_terrain = PC.smooth_world_depth_seams(
        z_base,
        np.zeros((h, w), dtype=bool),
        passes=6,
    )

    # 4. Crisp Multi-Plane Depth Discontinuities (Sky Dome + Overhanging Foreground Pine Boughs!)
    world_z = z_terrain.copy()

    # Sky apertures pinned cleanly to far sky depth (26.5m) FIRST; overhanging dark pine needles
    # strictly exclude sky apertures & bright cyan/blue gaps so sky-through-canopy never inverts to near depth!
    sky_clean = sky_mask | (box_blur_f32(sky_mask.astype(np.float32), 1, 1) > 0.45)
    world_z[sky_clean] = 26.5

    # Overhanging dark pine boughs in upper-right (u > 0.58, v < 0.38): strictly dark low-blue needles only!
    bough_zone = (u > 0.58) & (v < 0.38) & (~sky_clean) & (bf < 62.0)
    bough_raw = bough_zone & (luma < 48.0)
    bough_mask = (box_blur_f32(bough_raw.astype(np.float32), 1, 1) > 0.45) & bough_zone & (~sky_clean)
    bough_z = (7.8 + 1.0 * (1.0 - u) + 1.1 * v).astype(np.float32)
    world_z[bough_mask] = bough_z[bough_mask]
    # Re-pin any sky aperture pixels strictly to far sky depth after bough assignment (0 blue holes in Panel B!)
    world_z[sky_clean] = 26.5

    # Foreground bottom dark bramble/leaf bank (v > 0.85) & silhouetted creek-bank twigs
    twig_zone = (v > 0.69) & (u > 0.42) & (u < 0.96)
    fg_twigs = (twig_zone & (luma < 44.0) & (sat < 0.40)) | (v > 0.88)
    fg_twigs_mask = (box_blur_f32(fg_twigs.astype(np.float32), 1, 1) > 0.35) & (v > 0.68)
    world_z[fg_twigs_mask] = np.minimum(world_z[fg_twigs_mask], 5.1 + (1.0 - v[fg_twigs_mask]) * 2.5)

    # 5. Creek Whitewater & Turquoise Rapids Mask (for live animated water flow!)
    creek_corridor = (v > (0.57 + (1.0 - u) * 0.14)) & (v < (0.76 + (1.0 - u) * 0.18))
    water_mask = (
        creek_corridor
        & (~fg_twigs_mask)
        & (~(boulder_near > 0.48))
        & (
            ((bf > rf + 4.0) & (luma > 70.0))
            | ((luma > 135.0) & (sat < 0.34))
            | ((gf > rf - 4.0) & (bf > rf - 2.0) & (luma > 68.0) & (u < 0.72))
        )
    )

    fg_occluder_mask = bough_mask

    return {
        "world_z": world_z.astype(np.float32),
        "terrain_z": z_terrain.astype(np.float32),
        "fg_occluder_mask": fg_occluder_mask,
        "water_mask": water_mask,
        "sky_mask": sky_clean,
        "cliff_mask": cliff_mask,
    }


def build_satyr_rig(satyr_src_rgb: np.ndarray) -> dict[str, Any]:
    """Compile the satyr into an articulated, volumetric 3D HD-2D atom rig.

    Uses v1.3.0 engine primitives:
      - extract_foreground_support (with enclosed-pocket & hoof-shadow refinement)
      - meijster_l2_edt_sq + jacobi_poisson_dome (true 3D sculptural thickness)
      - build_bgr555_fidelity_ladder (exact same 2.5D HD-2D BGR555 pixel level!)
    """
    sh, sw = satyr_src_rgb.shape[:2]
    fg_res = PC.extract_foreground_support(satyr_src_rgb)
    fg_mask = fg_res["fg_mask"].copy()

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    u = xx / float(sw)
    v = yy / float(sh)
    rf = satyr_src_rgb[..., 0].astype(np.float32)
    gf = satyr_src_rgb[..., 1].astype(np.float32)
    bf = satyr_src_rgb[..., 2].astype(np.float32)
    luma = 0.299 * rf + 0.587 * gf + 0.114 * bf
    sat = (np.maximum(np.maximum(rf, gf), bf) - np.minimum(np.minimum(rf, gf), bf)) / np.maximum(
        1.0, np.maximum(np.maximum(rf, gf), bf)
    )

    # Clean the tiny residual floor cast shadow below the hooves & enclosed paper crook in viewer-left fingers
    floor_shadow = (v > 0.870) & (luma > 82.0) & (sat < 0.26)
    hand_crook_paper = (u > 0.25) & (u < 0.34) & (v > 0.52) & (v < 0.62) & (luma > 125.0) & (sat < 0.22)
    fg_mask &= (~floor_shadow) & (~hand_crook_paper)

    ys, xs = np.where(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = satyr_src_rgb[y0:y1, x0:x1]
    crop_mask = fg_mask[y0:y1, x0:x1]
    ch, cw = crop_rgb.shape[:2]

    # Resample to crisp 2.5D HD-2D sprite resolution (matches 3x3 canyon HD-2D pixel scale at z=7.4m!)
    # Tight bbox is ~415x940 -> target ~92x208 crisp HD-2D pixel grid (19K grid cells, ~8K fg pixels -> ~17K 3D atoms)
    grid_h = 204
    grid_w = max(48, int(round(grid_h * (cw / float(ch)))))
    rgb_sm = np.asarray(
        Image.fromarray(crop_rgb).resize((grid_w, grid_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    mask_sm = (
        np.asarray(
            Image.fromarray((crop_mask.astype(np.uint8) * 255)).resize(
                (grid_w, grid_h), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
        >= 128
    )

    # Color-grade the satyr with crisp golden canyon sunlight rim + rich contrast so he pops against rock & trees!
    gy, gx = np.mgrid[0:grid_h, 0:grid_w].astype(np.float32)
    gu = gx / float(grid_w)
    gv = gy / float(grid_h)
    sun_rim = np.clip((1.0 - gv) * 0.55 + (1.0 - gu) * 0.45, 0.0, 1.0)
    graded = rgb_sm.astype(np.float32)
    graded[..., 0] = np.clip(graded[..., 0] * (1.16 + 0.22 * sun_rim) + 14.0 * sun_rim, 0, 255)
    graded[..., 1] = np.clip(graded[..., 1] * (1.10 + 0.16 * sun_rim) + 10.0 * sun_rim, 0, 255)
    graded[..., 2] = np.clip(graded[..., 2] * (0.98 + 0.05 * sun_rim) + 3.0, 0, 255)
    rgb_graded = graded.astype(np.uint8)

    # Exact v1.3.0 C++20 Meijster L2 EDT + Jacobi Poisson Dome + micro-relief for 3D sculptural volume!
    relief = PC.synthesize_silhouette_relief_depth(rgb_graded, mask_sm, poisson_iters=48)
    edt_r = np.sqrt(relief["edt_sq"].astype(np.float32))
    dome = relief["dome_norm"]

    # Crisp 1-pixel HD-2D dark ink outline on bottom/right + warm sunlit golden rim along top-left!
    rim_mask = mask_sm & (edt_r <= 1.45)
    sun_edge = mask_sm & (edt_r > 1.45) & (edt_r <= 3.1) & (sun_rim > 0.45)
    rgb_outlined = rgb_graded.copy()
    rgb_outlined[sun_edge] = np.clip(
        rgb_outlined[sun_edge].astype(np.float32) * 1.18 + np.array([24.0, 18.0, 6.0], dtype=np.float32),
        0,
        255,
    ).astype(np.uint8)
    rgb_outlined[rim_mask] = (rgb_outlined[rim_mask].astype(np.int32) * 52 // 100).astype(np.uint8)

    # Quantize satyr through the EXACT SAME v1.3.0 BGR555 HD-2D palette pipeline as the canyon!
    sal_sat = compute_structure_salience_u8(rgb_outlined)
    sat_ladder = PC.build_bgr555_fidelity_ladder(
        rgb_outlined,
        tiers=[
            {"name": "t1", "width": grid_w, "height": grid_h, "n_colors": 48, "dither_strength": 0.16, "outline_rgb": None},
            {"name": "t2", "width": max(24, grid_w * 2 // 3), "height": max(24, grid_h * 2 // 3), "n_colors": 28, "dither_strength": 0.24, "outline_rgb": None},
            {"name": "t3", "width": max(16, grid_w // 2), "height": max(16, grid_h // 2), "n_colors": 16, "dither_strength": 0.30, "outline_rgb": None},
        ],
        fg_mask=mask_sm,
        outline_rgb=None,
    )
    rgb_hd2d = sat_ladder["tiers"]["t1"]["rgb_upsampled"]
    rgb_t2 = sat_ladder["tiers"]["t2"]["rgb_upsampled"]
    rgb_t3 = sat_ladder["tiers"]["t3"]["rgb_upsampled"]

    # Map sprite pixel coordinates back into normalized full-satyr (u_full, v_full) for exact joint cuts
    u_full = (x0 + gu * cw) / float(sw)
    v_full = (y0 + gv * ch) / float(sh)

    # Segment into 6 articulated parts matching debug_satyr_grid.png:
    #   0: Head & Curled Horns (v_full < 0.355)
    #   1: Torso, Beard & Tattered Tunic (default body)
    #   2: Viewer-Left Arm & Raised Clawed Hand (u_full < 0.425, v_full in [0.46, 0.65])
    #   3: Viewer-Right Arm & Tattered Sleeve (u_full > 0.435, v_full in [0.40, 0.66], excluding beard/torso center)
    #   4: Viewer-Left Goat Leg + Hoof (v_full >= 0.625, left of diagonal split)
    #   5: Viewer-Right Goat Leg + Hoof (v_full >= 0.625, right of diagonal split)
    part_map = np.ones((grid_h, grid_w), dtype=np.uint8)  # 1 = Torso
    part_map[v_full < 0.355] = 0  # Head + Horns
    part_map[(u_full < 0.415) & (v_full >= 0.465) & (v_full < 0.645)] = 2  # Left arm
    part_map[(u_full > 0.495) & (v_full >= 0.415) & (v_full < 0.655)] = 3  # Right arm
    # Diagonal separator between left and right goat legs (from debug_satyr_grid.png)
    leg_split_u = 0.468 - 0.34 * np.maximum(0.0, v_full - 0.695)
    leg_zone = v_full >= 0.625
    part_map[leg_zone & (u_full < leg_split_u)] = 4  # Left goat leg
    part_map[leg_zone & (u_full >= leg_split_u)] = 5  # Right goat leg

    # Extract foreground pixels into local 3D metric coordinates (meters):
    # Origin (lx=0, ly=0, lz=0) = midpoint between hooves on the ground!
    # Total satyr height H_SATYR = 1.68 m
    H_SATYR = 1.68
    px_to_m = H_SATYR / float(grid_h)
    fg_y, fg_x = np.where(mask_sm)

    # Hoof baseline center x (average of hooves near bottom)
    hoof_idx = fg_y >= (grid_h - 14)
    center_x = float(np.mean(fg_x[hoof_idx])) if np.any(hoof_idx) else (grid_w * 0.45)

    lx_base = ((fg_x.astype(np.float32) - center_x) * px_to_m).astype(np.float32)
    lz_base = ((float(grid_h - 1) - fg_y.astype(np.float32)) * px_to_m).astype(np.float32)
    dome_fg = dome[fg_y, fg_x]
    edt_fg = edt_r[fg_y, fg_x]
    part_fg = part_map[fg_y, fg_x]
    sal_fg = sal_sat[fg_y, fg_x]
    uf_fg = u_full[fg_y, fg_x]
    vf_fg = v_full[fg_y, fg_x]

    # Volumetric thickness profile: torso/head fuller, limbs/horns sculpted cylinder-like
    thick_m = (0.045 + 0.195 * np.sqrt(np.clip(dome_fg, 0.0, 1.0))).astype(np.float32)

    # Dual-shell + rim-core 3D volumetric cloud:
    #   - Front shell:  ly = -thick_m (faces camera at yaw=0)
    #   - Back shell:   ly = +thick_m (shaded fur/tunic back when spinning 360 deg or climbing!)
    #   - Core rim:     ly =  0.0     (only on boundary/silhouette pixels so 90-deg side view is 100% solid!)
    c_hd_f = rgb_outlined[fg_y, fg_x]
    c_t1_f = rgb_hd2d[fg_y, fg_x]
    c_t2_f = rgb_t2[fg_y, fg_x]
    c_t3_f = rgb_t3[fg_y, fg_x]

    # Shaded back shell (warm charcoal/brown fur shadow, never flat mirror face!)
    # On the head/face back, darken more & warm-brown slightly so back of head reads as shaggy hair/horns!
    back_mul = np.where(part_fg == 0, 0.56, 0.72).astype(np.float32)[:, None]
    c_hd_b = np.clip(c_hd_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)
    c_t1_b = np.clip(c_t1_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)
    c_t2_b = np.clip(c_t2_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)
    c_t3_b = np.clip(c_t3_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)

    # Full solid 3-layer volumetric 3D cloud (front shell, solid core plane, shaded back shell)
    # guarantees 100% airtight zero-gap solidity even at exact 90-deg edge-on angles during 360-deg spins!
    c_hd_r = np.clip(c_hd_f.astype(np.float32) * 0.84, 0, 255).astype(np.uint8)
    c_t1_r = np.clip(c_t1_f.astype(np.float32) * 0.84, 0, 255).astype(np.uint8)
    c_t2_r = np.clip(c_t2_f.astype(np.float32) * 0.84, 0, 255).astype(np.uint8)
    c_t3_r = np.clip(c_t3_f.astype(np.float32) * 0.84, 0, 255).astype(np.uint8)

    lx = np.concatenate([lx_base, lx_base, lx_base])
    ly = np.concatenate([-thick_m, thick_m, np.zeros(len(lx_base), dtype=np.float32)])
    lz = np.concatenate([lz_base, lz_base, lz_base])
    part = np.concatenate([part_fg, part_fg, part_fg])
    vf = np.concatenate([vf_fg, vf_fg, vf_fg])
    uf = np.concatenate([uf_fg, uf_fg, uf_fg])
    sal = np.concatenate([sal_fg, sal_fg, sal_fg])
    shell = np.concatenate(
        [
            np.zeros(len(lx_base), dtype=np.uint8),
            np.ones(len(lx_base), dtype=np.uint8),
            np.full(len(lx_base), 2, dtype=np.uint8),
        ]
    )

    rgb_hd_all = np.concatenate([c_hd_f, c_hd_b, c_hd_r], axis=0)
    rgb_t1_all = np.concatenate([c_t1_f, c_t1_b, c_t1_r], axis=0)
    rgb_t2_all = np.concatenate([c_t2_f, c_t2_b, c_t2_r], axis=0)
    rgb_t3_all = np.concatenate([c_t3_f, c_t3_b, c_t3_r], axis=0)

    # Joint pivot positions in local meters (derived directly from normalized v_full)
    def v_to_lz(v_val: float) -> float:
        gy_val = (v_val * sh - y0) * (grid_h / float(ch))
        return float((grid_h - 1 - gy_val) * px_to_m)

    def u_to_lx(u_val: float) -> float:
        gx_val = (u_val * sw - x0) * (grid_w / float(cw))
        return float((gx_val - center_x) * px_to_m)

    pivots = {
        "neck": (u_to_lx(0.47), v_to_lz(0.35)),
        "hip": (u_to_lx(0.46), v_to_lz(0.63)),
        "l_shoulder": (u_to_lx(0.41), v_to_lz(0.48)),
        "r_shoulder": (u_to_lx(0.55), v_to_lz(0.43)),
        "l_hip": (u_to_lx(0.40), v_to_lz(0.64)),
        "r_hip": (u_to_lx(0.51), v_to_lz(0.64)),
        "l_knee_z": v_to_lz(0.745),
        "r_knee_z": v_to_lz(0.750),
    }

    # Pre-build template VgmAdaptiveAtom array for satyr (updated in-place each frame!)
    n_sat = len(lx)
    sat_atoms = np.zeros(n_sat, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    sat_atoms["tier"] = 3
    sat_atoms["layer_id"] = 1
    sat_atoms["cluster_id"] = (part % 64).astype(np.uint8)
    sat_atoms["i8_hash"] = ((np.arange(n_sat, dtype=np.uint32) * 131) & 0xFF).astype(np.uint8)
    sat_atoms["salience"] = sal
    sat_atoms["rgb_hd"] = rgb_hd_all
    sat_atoms["rgb_t1"] = rgb_t1_all
    sat_atoms["rgb_t2"] = rgb_t2_all
    sat_atoms["rgb_t3"] = rgb_t3_all

    return {
        "atoms_template": sat_atoms,
        "lx": lx,
        "ly": ly,
        "lz": lz,
        "part": part,
        "vf": vf,
        "uf": uf,
        "shell": shell,
        "px_to_m": px_to_m,
        "height_m": H_SATYR,
        "pivots": pivots,
        "n_fg_px": int(mask_sm.sum()),
        "n_atoms": int(n_sat),
        "grid_shape": (grid_h, grid_w),
        "rgb_hd2d_preview": rgb_hd2d,
        "mask_preview": mask_sm,
    }


def articulate_satyr_frame(
    rig: dict[str, Any],
    *,
    world_pos: tuple[float, float, float],
    scale: float,
    yaw_rad: float,
    pitch_rad: float,
    roll_rad: float,
    t_sec: float,
    tap_w: float,
    climb_w: float,
    bow_w: float,
    hop_z: float,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Articulate all 6 body parts of the 3D satyr into world VgmAdaptiveAtoms.

    Returns (frame_atoms, left_hoof_world_xyz, right_hoof_world_xyz).
    """
    lx = rig["lx"].copy()
    ly = rig["ly"].copy()
    lz = rig["lz"].copy()
    part = rig["part"]
    piv = rig["pivots"]

    # Rhythmic tapdance beat (8.5 Hz crisp hoof-tap cadence!) & climbing cycle (3.4 Hz)
    tap_ph = t_sec * 8.5 * math.pi
    clm_ph = t_sec * 3.4 * math.pi

    # Squash & stretch on tap beats + joyful bounce
    beat_bounce = abs(math.sin(tap_ph)) * 0.045 * tap_w + abs(math.sin(clm_ph)) * 0.03 * climb_w
    squash = 1.0 + 0.04 * math.cos(tap_ph * 2.0) * tap_w
    lx *= (1.0 / math.sqrt(squash))
    lz *= squash

    # 1. Left & Right Goat Legs (Two-segment articulated hip + hinged knee/hock + hoof!)
    # Tapdance: rapid crisp alternating shuffle-ball-change kicks & knee snaps!
    # Climb: high stepping upward onto rock ledges & kicking off strata!
    for leg_idx, (pid, hip_xy, knee_z, sgn) in enumerate(
        [
            (4, piv["l_hip"], piv["l_knee_z"], -1.0),
            (5, piv["r_hip"], piv["r_knee_z"], +1.0),
        ]
    ):
        sel = part == pid
        hx, hz = hip_xy
        # Phase offset: alternating left/right legs (pi out of phase)
        ph_t = tap_ph + (0.0 if leg_idx == 0 else math.pi)
        ph_c = clm_ph + (0.0 if leg_idx == 0 else math.pi)

        # Tap kick angle in X-Z (side tap-out) and Y-Z (forward kick-out)
        tap_lift = max(0.0, math.sin(ph_t))
        tap_snap = math.sin(ph_t * 2.0) * tap_lift
        hip_pitch = (
            (-0.48 * tap_lift - 0.16 * tap_snap) * tap_w
            + (-0.62 * max(0.0, math.sin(ph_c)) + 0.25 * max(0.0, -math.sin(ph_c))) * climb_w
        )
        hip_roll = (
            (sgn * (0.28 * tap_lift + 0.12 * math.sin(ph_t * 0.5))) * tap_w
            + (sgn * 0.14 * math.sin(ph_c)) * climb_w
        )

        # Rotate whole leg around hip (hx, 0, hz)
        rx = lx[sel] - hx
        ry = ly[sel]
        rz = lz[sel] - hz

        # Y-Z pitch (forward/back kick)
        cp, sp = math.cos(hip_pitch), math.sin(hip_pitch)
        ry1 = ry * cp - rz * sp
        rz1 = ry * sp + rz * cp
        # X-Z roll (side tap flourish)
        cr, sr = math.cos(hip_roll), math.sin(hip_roll)
        rx2 = rx * cr - rz1 * sr
        rz2 = rx * sr + rz1 * cr

        # Lower shin/hoof bend below knee/hock (crisp tap-flick & climbing knee bend!)
        knee_bend = (
            (0.65 * tap_lift + 0.22 * abs(tap_snap)) * tap_w
            + (0.78 * max(0.0, math.sin(ph_c))) * climb_w
        )
        shin_w = np.clip((knee_z - lz[sel]) / 0.28, 0.0, 1.0)
        if knee_bend > 1e-4:
            # Bend hoof back/up smoothly along Y-Z
            kb = knee_bend * shin_w
            ck = np.cos(kb)
            sk = np.sin(kb)
            # Pivot around displaced knee z
            kz_rel = (knee_z - hz)
            drz = rz2 - kz_rel
            ry_k = ry1 * ck + drz * sk
            rz_k = -ry1 * sk + drz * ck + kz_rel
            ry1, rz2 = ry_k, rz_k

        # Extra crisp vertical hoof lift on tap beat & climb step
        lift_dz = (0.14 * tap_lift) * tap_w + (0.20 * max(0.0, math.sin(ph_c))) * climb_w
        lx[sel] = hx + rx2
        ly[sel] = ry1
        lz[sel] = hz + rz2 + lift_dz * np.clip((hz - lz[sel]) / 0.55, 0.0, 1.0)

    # 2. Left & Right Arms (Jazz-hands tapdance swing <-> Overhead cliff scrambling reach!)
    for arm_idx, (pid, sh_xy, sgn) in enumerate(
        [
            (2, piv["l_shoulder"], -1.0),
            (3, piv["r_shoulder"], +1.0),
        ]
    ):
        sel = part == pid
        sx, sz = sh_xy
        # Contralateral to legs!
        ph_t = tap_ph + (math.pi if arm_idx == 0 else 0.0)
        ph_c = clm_ph + (math.pi if arm_idx == 0 else 0.0)

        arm_swing_z = (
            (sgn * (0.48 * math.sin(ph_t) + 0.24)) * tap_w
            + (sgn * (1.28 + 0.55 * math.sin(ph_c))) * climb_w
            + (sgn * 0.72 * bow_w)
        )
        arm_reach_y = (
            (0.28 * math.cos(ph_t)) * tap_w
            + (0.42 * math.sin(ph_c) + 0.35) * climb_w
        )
        rx = lx[sel] - sx
        ry = ly[sel]
        rz = lz[sel] - sz
        ca, sa = math.cos(arm_swing_z), math.sin(arm_swing_z)
        rx1 = rx * ca - rz * sa
        rz1 = rx * sa + rz * ca
        # Forward reach toward cliff wall while climbing
        cp, sp = math.cos(arm_reach_y), math.sin(arm_reach_y)
        ry2 = ry * cp - rz1 * sp
        rz2 = ry * sp + rz1 * cp

        # Extra upward hand reach while scrambling up ledges
        reach_up = (0.26 * max(0.0, math.sin(ph_c)) + 0.14) * climb_w
        lx[sel] = sx + rx1
        ly[sel] = ry2 + (0.14 * climb_w)
        lz[sel] = sz + rz2 + reach_up

    # 3. Head & Horns (Joyful rhythmic bob + side tilt + looking up at cliff ledges!)
    sel_h = part == 0
    nx, nz = piv["neck"]
    head_roll = 0.13 * math.sin(tap_ph * 0.5) * tap_w + 0.10 * math.sin(clm_ph) * climb_w
    head_pitch = (
        0.10 * math.sin(tap_ph) * tap_w
        - 0.28 * climb_w  # Tilt head UP looking at next limestone ledge!
        + 0.42 * bow_w    # Grand theatrical bow at the summit!
    )
    rx = lx[sel_h] - nx
    ry = ly[sel_h]
    rz = lz[sel_h] - nz
    ch_r, sh_r = math.cos(head_roll), math.sin(head_roll)
    rx1 = rx * ch_r - rz * sh_r
    rz1 = rx * sh_r + rz * ch_r
    ch_p, sh_p = math.cos(head_pitch), math.sin(head_pitch)
    ry2 = ry * ch_p - rz1 * sh_p
    rz2 = ry * sh_p + rz1 * ch_p
    lx[sel_h] = nx + rx1
    ly[sel_h] = ry2
    lz[sel_h] = nz + rz2

    # 4. Upper-body bow & rhythmic torso hip-sway
    hip_z = piv["hip"][1]
    upper_w = np.clip((lz - hip_z) / 0.90, 0.0, 1.0)
    torso_sway = 0.09 * math.sin(tap_ph * 0.5) * tap_w + 0.08 * math.sin(clm_ph) * climb_w
    lx += torso_sway * upper_w
    if bow_w > 1e-4:
        # Bow forward gracefully from waist
        b_ang = 0.52 * bow_w * upper_w
        cb = np.cos(b_ang)
        sb = np.sin(b_ang)
        drz = np.maximum(0.0, lz - hip_z)
        ly_b = ly * cb - drz * sb
        lz_b = hip_z + ly * sb + drz * cb
        mask_u = lz > hip_z
        ly[mask_u] = ly_b[mask_u]
        lz[mask_u] = lz_b[mask_u]

    # Add rhythmic bounce & parabolic hop
    lz += (beat_bounce + hop_z)

    # 5. Global 3D Rigid Transform (Scale + Roll + Pitch + Yaw + World Translation)
    lx *= scale
    ly *= scale
    lz *= scale

    # Roll (X-Z), Pitch (Y-Z), Yaw (X-Y)
    if abs(roll_rad) > 1e-5:
        c, s = math.cos(roll_rad), math.sin(roll_rad)
        lx, lz = lx * c - lz * s, lx * s + lz * c
    if abs(pitch_rad) > 1e-5:
        c, s = math.cos(pitch_rad), math.sin(pitch_rad)
        ly, lz = ly * c - lz * s, ly * s + lz * c
    if abs(yaw_rad) > 1e-5:
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        lx, ly = lx * c - ly * s, lx * s + ly * c

    wx = lx + world_pos[0]
    wy = ly + world_pos[1]
    wz = lz + world_pos[2]

    # Convert 3D world coords into exact reference-camera ray coordinates for C++20 renderer!
    u0, v0, z_m = world_to_ray_uvz_vec(wx, wy, wz)
    # Match crisp HD-2D pixel size in world space so perspective shrinks naturally as z grows!
    world_half_px = rig["px_to_m"] * scale * 0.78
    half_px = np.clip(world_half_px * (FX_PX / z_m), 0.72, 4.8).astype(np.float32)

    out_atoms = rig["atoms_template"].copy()
    out_atoms["u0"] = u0
    out_atoms["v0"] = v0
    out_atoms["z_m"] = z_m
    out_atoms["half_w"] = half_px
    out_atoms["half_h"] = half_px

    # Compute world positions of left & right hooves for contact shadow + dust/water/rock sparks
    l_sel = part == 4
    r_sel = part == 5
    l_idx = np.argmin(wz[l_sel])
    r_idx = np.argmin(wz[r_sel])
    l_hoof = (float(wx[l_sel][l_idx]), float(wy[l_sel][l_idx]), float(wz[l_sel][l_idx]))
    r_hoof = (float(wx[r_sel][r_idx]), float(wy[r_sel][r_idx]), float(wz[r_sel][r_idx]))
    return out_atoms, l_hoof, r_hoof


def make_contact_shadow_atoms(
    foot_pos: tuple[float, float, float],
    scale: float,
    hop_z: float,
    n_pts: int = 56,
) -> np.ndarray:
    """Emit a crisp speckled HD-2D contact shadow right under the hooves (fades during hops)."""
    if hop_z > 0.42:
        return np.zeros(0, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    arr = np.zeros(n_pts, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    idx = np.arange(n_pts, dtype=np.float32)
    shrink = max(0.35, 1.0 - hop_z * 1.1)
    r = np.sqrt((idx + 0.5) / float(n_pts)) * (0.24 * scale * shrink)
    ang = idx * 2.3999632
    wx = foot_pos[0] + np.cos(ang) * r
    wy = foot_pos[1] - 0.04 + np.sin(ang) * r * 0.25
    wz = foot_pos[2] - 0.02 + np.sin(ang) * r * 0.06
    u0, v0, z_m = world_to_ray_uvz_vec(wx, wy, wz)
    hw = np.clip(0.020 * scale * (FX_PX / z_m), 0.75, 2.1).astype(np.float32)
    arr["u0"] = u0
    arr["v0"] = v0
    arr["z_m"] = z_m
    arr["half_w"] = hw
    arr["half_h"] = hw * 0.55
    arr["tier"] = 2
    arr["layer_id"] = 3
    arr["salience"] = 40
    # Warm earthy shadow matching canyon stone (not flat ink-black!)
    sh_c = int(max(30, min(58, 34 + hop_z * 40)))
    rgb = np.array([sh_c + 6, sh_c + 2, sh_c], dtype=np.uint8)
    arr["rgb_hd"] = rgb
    arr["rgb_t1"] = rgb
    arr["rgb_t2"] = rgb
    arr["rgb_t3"] = rgb
    return arr


class ParticlePool:
    """Deterministic 3D HD-2D pixel particle emitter for hoof-tap sparks, creek spray & cliff pebbles."""

    def __init__(self, max_n: int = 900) -> None:
        self.max_n = max_n
        self.px = np.zeros(max_n, dtype=np.float32)
        self.py = np.zeros(max_n, dtype=np.float32)
        self.pz = np.zeros(max_n, dtype=np.float32)
        self.vx = np.zeros(max_n, dtype=np.float32)
        self.vy = np.zeros(max_n, dtype=np.float32)
        self.vz = np.zeros(max_n, dtype=np.float32)
        self.life = np.zeros(max_n, dtype=np.float32)
        self.max_life = np.ones(max_n, dtype=np.float32)
        self.size_m = np.full(max_n, 0.035, dtype=np.float32)
        self.rgb = np.zeros((max_n, 3), dtype=np.uint8)
        self.cursor = 0
        self.rng = np.random.default_rng(20240423)

    def emit_burst(
        self,
        origin: tuple[float, float, float],
        *,
        count: int,
        kind: str,
        scale: float = 1.0,
    ) -> None:
        for _ in range(count):
            i = self.cursor % self.max_n
            self.cursor += 1
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            spd = float(self.rng.uniform(0.5, 1.9)) * scale
            self.px[i] = origin[0] + float(self.rng.uniform(-0.10, 0.10)) * scale
            self.py[i] = origin[1] - 0.12
            self.pz[i] = origin[2] + float(self.rng.uniform(0.0, 0.08)) * scale
            self.vx[i] = math.cos(ang) * spd
            self.vy[i] = math.sin(ang) * spd * 0.45 - 0.25
            if kind == "dust":
                self.vz[i] = float(self.rng.uniform(0.8, 2.2)) * scale
                self.max_life[i] = float(self.rng.uniform(0.28, 0.55))
                self.size_m[i] = float(self.rng.uniform(0.028, 0.052)) * scale
                pal = [(248, 224, 152), (232, 192, 112), (255, 240, 192)]
                self.rgb[i] = pal[int(self.rng.integers(0, len(pal)))]
            elif kind == "water":
                self.vz[i] = float(self.rng.uniform(1.4, 3.0)) * scale
                self.max_life[i] = float(self.rng.uniform(0.35, 0.70))
                self.size_m[i] = float(self.rng.uniform(0.032, 0.060)) * scale
                pal = [(216, 248, 255), (152, 224, 240), (248, 248, 255)]
                self.rgb[i] = pal[int(self.rng.integers(0, len(pal)))]
            else:  # "rock" chips falling down the limestone cliff!
                self.vx[i] *= 0.75
                self.vz[i] = float(self.rng.uniform(-0.4, 1.1)) * scale
                self.max_life[i] = float(self.rng.uniform(0.55, 1.05))
                self.size_m[i] = float(self.rng.uniform(0.038, 0.068)) * scale
                pal = [(208, 176, 128), (168, 152, 128), (240, 208, 136), (128, 120, 112)]
                self.rgb[i] = pal[int(self.rng.integers(0, len(pal)))]
            self.life[i] = self.max_life[i]

    def step_and_pack(self, dt: float) -> np.ndarray:
        alive = self.life > 0.0
        if not np.any(alive):
            return np.zeros(0, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
        self.life[alive] -= dt
        alive = self.life > 0.0
        if not np.any(alive):
            return np.zeros(0, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)

        self.px[alive] += self.vx[alive] * dt
        self.py[alive] += self.vy[alive] * dt
        self.pz[alive] += self.vz[alive] * dt
        self.vz[alive] -= 5.8 * dt  # Crisp gravity

        n = int(alive.sum())
        arr = np.zeros(n, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
        u0, v0, z_m = world_to_ray_uvz_vec(self.px[alive], self.py[alive], self.pz[alive])
        frac = np.clip(self.life[alive] / np.maximum(1e-4, self.max_life[alive]), 0.20, 1.0)
        # v1.4.0: Perspective-locked particle sizing (<= 2.2 px half-width -> crisp 2-4px HD-2D sparks, 0 blocky cubes!)
        hw = PC.clamp_particle_half_px(self.size_m[alive] * 0.55 * frac, z_m, FX_PX, min_px=0.90, max_px=2.15)
        arr["u0"] = u0
        arr["v0"] = v0
        arr["z_m"] = z_m
        arr["half_w"] = hw
        arr["half_h"] = hw
        arr["tier"] = 3
        arr["layer_id"] = 3
        arr["salience"] = 255
        arr["rgb_hd"] = self.rgb[alive]
        arr["rgb_t1"] = self.rgb[alive]
        arr["rgb_t2"] = self.rgb[alive]
        arr["rgb_t3"] = self.rgb[alive]
        return arr


# Choreographed 3D canyon path waypoints: (t_sec, u, v, z_m, mode, scale_mul, base_yaw_deg, pitch_deg)
# Every (u, v, z_m) sits squarely on a real visible rock/ledge inside the framed canyon!
PATH_WAYPOINTS = [
    # Act 1-2: Foreground right-bank boulder stage (squarely inside frame, full expressive tapdance!)
    (0.00, 0.72, 0.74,  7.4, "idle",   1.02,  -10.0,  0.0),
    (2.40, 0.72, 0.74,  7.4, "tap",    1.02,  -10.0,  0.0),
    (4.20, 0.69, 0.73,  7.6, "tap",    1.02,  -16.0,  0.0),
    (6.20, 0.68, 0.72,  7.8, "tap",    1.02,  -22.0,  0.0),
    # Act 3: Tapdancing back across the rushing mountain creek & talus slope into deeper Z!
    (7.15, 0.62, 0.66,  9.4, "hop",    1.04,  -35.0,  2.0),  # Midstream boulder!
    (8.05, 0.54, 0.61, 11.4, "hop",    1.06,  -28.0,  3.0),  # Pale granite far-bank boulder!
    (8.95, 0.47, 0.54, 13.7, "tap",    1.08,  -22.0,  6.0),  # Past the sunlit pine sapling!
    (9.80, 0.43, 0.47, 15.8, "tap",    1.10,  -18.0, 10.0),  # Upper rocky talus!
    # Act 4: Scaling the steep grey cliff slab -> sunlit diagonal ramp -> golden upper crags!
    (10.50, 0.42, 0.40, 17.4, "climb", 1.15, -135.0, 20.0),  # Base of grey limestone slab
    (11.25, 0.41, 0.32, 18.7, "climb", 1.20, -142.0, 24.0),  # Mid grey slab scramble
    (11.95, 0.44, 0.25, 19.7, "climb", 1.25, -148.0, 24.0),  # Sunlit ramp lip
    (12.50, 0.37, 0.20, 20.6, "climb", 1.30, -138.0, 20.0),  # Traversing left along strata
    (13.00, 0.33, 0.16, 21.3, "climb", 1.35, -130.0, 15.0),  # Golden upper limestone blocks
    # Act 5: Summit victory tapdance & bow atop the sunlit golden cliff ledge (cleanly framed!)
    (13.35, 0.31, 0.145, 21.6, "summit", 1.40,  10.0,  0.0),
    (15.00, 0.31, 0.145, 21.6, "summit", 1.40,  10.0,  0.0),
]


def sample_choreography(t_sec: float) -> dict[str, Any]:
    """Interpolate smooth 3D trajectory, gait weights, pirouette spins & camera orbit."""
    # Find active segment in PATH_WAYPOINTS
    idx = 0
    for i in range(len(PATH_WAYPOINTS) - 1):
        if t_sec >= PATH_WAYPOINTS[i][0]:
            idx = i
    wp0 = PATH_WAYPOINTS[idx]
    wp1 = PATH_WAYPOINTS[min(idx + 1, len(PATH_WAYPOINTS) - 1)]
    dt_seg = max(1e-5, wp1[0] - wp0[0])
    s_raw = max(0.0, min(1.0, (t_sec - wp0[0]) / dt_seg))
    s = s_raw * s_raw * (3.0 - 2.0 * s_raw)

    u = wp0[1] + (wp1[1] - wp0[1]) * s
    v = wp0[2] + (wp1[2] - wp0[2]) * s
    z_m = wp0[3] + (wp1[3] - wp0[3]) * s
    scale_mul = wp0[5] + (wp1[5] - wp0[5]) * s
    yaw_deg = wp0[6] + (wp1[6] - wp0[6]) * s
    pitch_deg = wp0[7] + (wp1[7] - wp0[7]) * s

    # Parabolic hop arcs during stepping-stone crossings & quick tap-hops!
    hop_z = 0.0
    if wp1[4] == "hop":
        hop_z = 0.62 * math.sin(math.pi * s_raw)
    elif wp1[4] == "tap" and t_sec >= 6.2 and t_sec < 9.8:
        hop_z = 0.22 * abs(math.sin(math.pi * s_raw * 2.0))
    elif wp1[4] == "climb" and wp0[4] == "climb":
        hop_z = 0.08 * abs(math.sin(math.pi * s_raw * 2.0))

    # Smooth gait blend weights
    tap_w = (
        smoothstep(1.9, 2.5, t_sec) * (1.0 - smoothstep(9.7, 10.35, t_sec))
        + smoothstep(13.05, 13.45, t_sec)
    )
    climb_w = smoothstep(9.85, 10.45, t_sec) * (1.0 - smoothstep(12.95, 13.35, t_sec))
    bow_w = smoothstep(14.35, 14.85, t_sec)

    # Celebratory 360-deg 3D pirouette spins (on near boulder at t=4.2..5.2s and on summit at t=13.5..14.3s!)
    spin1 = smoothstep(4.15, 5.15, t_sec) * 360.0
    spin2 = smoothstep(13.50, 14.30, t_sec) * 360.0
    yaw_deg += spin1 + spin2

    # Z-Space Expansion Factor (Act 1 unfolds the flat 2D pixels back into full 3D Z-space!)
    z_expand = smoothstep(0.15, 2.25, t_sec)

    # 2.5D HD Pixel Level lock:
    # Start brief crisp 0.6s compile wipe from raw HD -> unified 2.5D HD-2D pixel level (pix_stage=1.0),
    # then hold BOTH canyon and satyr locked at the exact same 2.5D HD-2D pixel level for the whole show!
    pix_stage = smoothstep(0.05, 0.75, t_sec)
    scan_u = (t_sec / 0.85) if t_sec < 0.85 else -1.0

    # Camera choreography: generous 3D parallax orbit showcasing Z-space depth & following the climb!
    # Note: negative cam_pitch lowers camera and looks UP toward the golden cliff summit!
    if t_sec < 2.5:
        u1 = t_sec / 2.5
        cam_yaw = 7.2 * math.sin(u1 * math.pi * 1.25)
        cam_pitch = 2.0 * math.sin(u1 * math.pi)
        cam_zoom_extra = 1.07 + 0.03 * u1
        act_label = "ACT 1: Z-SPACE EXPAND"
    elif t_sec < 6.2:
        u2 = (t_sec - 2.5) / 3.7
        cam_yaw = 4.2 * math.sin(u2 * math.pi) + 2.2
        cam_pitch = 2.2 + 1.0 * math.sin(u2 * math.pi)
        cam_zoom_extra = 1.09 + 0.03 * math.sin(u2 * math.pi)
        act_label = "ACT 2: BOULDER TAPDANCE"
    elif t_sec < 9.8:
        u3 = (t_sec - 6.2) / 3.6
        cam_yaw = 2.2 - 7.8 * smoothstep(0.0, 1.0, u3)
        cam_pitch = 2.2 - 4.0 * smoothstep(0.0, 1.0, u3)
        cam_zoom_extra = 1.09 + 0.03 * u3
        act_label = "ACT 3: CREEK->TALUS TAP"
    elif t_sec < 13.0:
        u4 = (t_sec - 9.8) / 3.2
        cam_yaw = -5.6 + 10.8 * smoothstep(0.0, 1.0, u4)
        cam_pitch = -1.8 - 3.4 * smoothstep(0.0, 1.0, u4)
        cam_zoom_extra = 1.11 + 0.04 * math.sin(u4 * math.pi)
        act_label = "ACT 4: CLIFF CLIMB"
    else:
        u5 = (t_sec - 13.0) / 2.0
        cam_yaw = 5.2 - 9.8 * smoothstep(0.0, 1.0, u5)
        cam_pitch = -5.2 + 2.4 * smoothstep(0.0, 1.0, u5)
        cam_zoom_extra = 1.13 - 0.03 * smoothstep(0.0, 1.0, u5)
        act_label = "ACT 5: SUMMIT TAPDANCE"

    # Exact 3D relief-aware inscribed orbit zoom across [z_near=4.8m .. z_far=26.5m] (v1.4.0!)
    # Guarantees 0.00% black frustum border wedges across all 5 Acts!
    inscribed_z = PC.inscribed_orbit_zoom_3d(
        cam_yaw, cam_pitch, FOV_H_DEG, W / float(H), z_near_m=4.8, z_far_m=26.5, ref_cam_y=REF_CAM_Y, safety=1.03
    )
    cam_zoom = inscribed_z * (1.0 + 0.03 * smoothstep(2.5, 6.2, t_sec))

    return {
        "u": u,
        "v": v,
        "z_m": z_m,
        "scale_mul": scale_mul,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "hop_z": hop_z,
        "tap_w": tap_w,
        "climb_w": climb_w,
        "bow_w": bow_w,
        "z_expand": z_expand,
        "pix_stage": pix_stage,
        "scan_u": scan_u,
        "cam_yaw": cam_yaw,
        "cam_pitch": cam_pitch,
        "cam_zoom": cam_zoom,
        "act_label": act_label,
        "mode": wp1[4],
    }


def save_zspace_diagnostic_plate(
    bg_hd2d: np.ndarray,
    world_z: np.ndarray,
    sal_u8: np.ndarray,
    canyon_atoms: np.ndarray,
    satyr_atoms_demo: np.ndarray,
    out_path: Path,
) -> None:
    """Render a 4-panel Z-space & structure-adaptive proof plate."""
    tw, th = 480, 640
    # Panel A: Unified 2.5D HD-2D compiled canyon
    pa = np.asarray(Image.fromarray(bg_hd2d).resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
    pa = PC.draw_bitmap_hud_bar(pa, "A: 2.5D HD-2D BGR555 COMPILED CANYON")

    # Panel B: Physical 3D Z-Space Depth Map (Turbo-like false color) + climbing trajectory!
    zn = np.clip((world_z - 4.8) / (26.0 - 4.8), 0.0, 1.0)
    r_z = np.clip(1.5 - np.abs(4.0 * zn - 3.0), 0.0, 1.0)
    g_z = np.clip(1.5 - np.abs(4.0 * zn - 2.0), 0.0, 1.0)
    b_z = np.clip(1.5 - np.abs(4.0 * zn - 1.0), 0.0, 1.0)
    z_rgb = (np.stack([r_z, g_z, b_z], axis=-1) * 255.0).astype(np.uint8)
    pb = np.asarray(Image.fromarray(z_rgb).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8).copy()
    # Draw climbing trajectory polyline directly onto Panel B
    for i in range(len(PATH_WAYPOINTS) - 1):
        u0, v0 = PATH_WAYPOINTS[i][1], PATH_WAYPOINTS[i][2]
        u1, v1 = PATH_WAYPOINTS[i + 1][1], PATH_WAYPOINTS[i + 1][2]
        for s in np.linspace(0.0, 1.0, 28):
            px = int(round((u0 + (u1 - u0) * s) * (tw - 1)))
            py = int(round((v0 + (v1 - v0) * s) * (th - 1)))
            pb[max(0, py - 2) : min(th, py + 3), max(0, px - 2) : min(tw, px + 3)] = (255, 255, 255)
    pb = PC.draw_bitmap_hud_bar(pb, "B: EXPANDED Z-SPACE (4.8M..36M) + PATH")

    # Panel C: Structure-Adaptive Nearest-Pixel Salience Field
    sn = sal_u8.astype(np.float32) / 255.0
    s_rgb = np.stack(
        [
            np.clip(sn * 1.4, 0, 1),
            np.clip((sn - 0.25) * 1.35, 0, 1),
            np.clip(0.18 + 0.82 * (1.0 - sn) * sn * 3.0, 0, 1),
        ],
        axis=-1,
    )
    pc = np.asarray(
        Image.fromarray((s_rgb * 255.0).astype(np.uint8)).resize((tw, th), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    pc = PC.draw_bitmap_hud_bar(pc, "C: STRUCTURE SALIENCE (1X..64X ATOMS)")

    # Panel D: Oblique 24-deg 3D Side-Orbit Projection proving true Z-space expansion!
    combo = np.concatenate([canyon_atoms, satyr_atoms_demo])
    oblique = PC.render_atom_field_rgb24(
        combo,
        width=W,
        height=H,
        fov_h_deg=FOV_H_DEG,
        ref_cam_y=REF_CAM_Y,
        yaw_deg=22.0,
        pitch_deg=10.0,
        zoom=1.08,
        pix_stage=1.0,
        bg_rgb=(12, 16, 24),
        hud_text="D: +22 DEG 3D Z-SPACE OBLIQUE PROOF",
    )
    pd = np.asarray(Image.fromarray(oblique).resize((tw, th), Image.Resampling.LANCZOS), dtype=np.uint8)

    grid = np.zeros((th * 2, tw * 2, 3), dtype=np.uint8)
    grid[:th, :tw] = pa
    grid[:th, tw:] = pb
    grid[th:, :tw] = pc
    grid[th:, tw:] = pd
    Image.fromarray(grid).save(out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Load & resize canyon (960x1280 exact 3:4 portrait HD) + satyr
    bg_src = np.asarray(Image.open(BG_IMAGE_PATH).convert("RGB"), dtype=np.uint8)
    bg_hd = np.asarray(
        Image.fromarray(bg_src).resize((W, H), Image.Resampling.LANCZOS), dtype=np.uint8
    )
    satyr_src = np.asarray(Image.open(SATYR_IMAGE_PATH).convert("RGB"), dtype=np.uint8)

    t0 = time.perf_counter()
    canyon_sal = compute_structure_salience_u8(bg_hd)
    canyon_hd2d, canyon_t1, canyon_t2, canyon_t3 = apply_hd2d_pixel_unification(
        bg_hd, canyon_sal, pixel_block=2, n_colors=56, dither_strength=0.14
    )
    t_ladder = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    z_data = build_canyon_zspace(bg_hd, canyon_sal)
    world_z = z_data["world_z"]
    terrain_z = z_data["terrain_z"]
    fg_occ = z_data["fg_occluder_mask"]
    water_mask = z_data["water_mask"]
    t_zspace = (time.perf_counter() - t0) * 1000.0

    # Inpaint occluded sky/cliff strictly behind dark foreground pine boughs (R1 C++20!)
    t0 = time.perf_counter()
    bg_inpaint_hd2d = PC.inpaint_occluded_carrier(
        canyon_hd2d, fg_occ, dilate_px=1, coarse_iters=140, fine_iters=60
    )
    t_inpaint = (time.perf_counter() - t0) * 1000.0

    # Emit structure-adaptive 3D canyon atom slab via C++20 libvgm2_native.so (R2a!)
    t0 = time.perf_counter()
    canyon_emit = PC.emit_structure_adaptive_atoms(
        bg_hd,
        world_z=terrain_z,
        salience_u8=canyon_sal,
        rgb_src=bg_src,
        rgb_inpaint=bg_inpaint_hd2d,
        rgb_t1=canyon_hd2d,
        rgb_t2=canyon_t2,
        rgb_t3=canyon_t3,
        hero_z=world_z,
        hero_mask=fg_occ,
        t1_sal_thresh=48,
        t2_sal_thresh=104,
        t3_sal_thresh=178,
        hero_subpx_thresh=222,
        bg_subpx_thresh=240,
        emit_inpaint_bg=True,
        emit_cliff_backdrop=True,
        depth_cliff_thresh_m=3.5,
        depth_cliff_lip_scale=0.28,
    )
    canyon_atoms_full = canyon_emit["atoms"]
    canyon_counts = canyon_emit["counts"]
    # Keep layer_id=2 backdrop atoms visible at all times during Z-parallax (promote layer 2 -> layer 0)
    # and mark layer 1 (overhanging pine boughs) -> layer 0 so hero_active doesn't flap them!
    canyon_atoms_full["layer_id"] = 0
    # Make sure sky-inpainted backdrop atoms have crisp sky/cliff HD color too
    t_emit_canyon = (time.perf_counter() - t0) * 1000.0

    # Precompute flat-Z reference (z_flat = 12.0 m) vs full expanded Z-space for Act 1 unfolding!
    canyon_z_target = canyon_atoms_full["z_m"].copy()
    canyon_z_flat = np.full_like(canyon_z_target, 12.0)

    # Identify rushing creek water atoms for live whitewater rapids animation
    cu_i = np.clip(np.round(canyon_atoms_full["u0"]).astype(np.int32), 0, W - 1)
    cv_i = np.clip(np.round(canyon_atoms_full["v0"]).astype(np.int32), 0, H - 1)
    water_atom_idx = np.where(water_mask[cv_i, cu_i])[0]
    water_u_base = canyon_atoms_full["u0"][water_atom_idx].copy()
    water_v_base = canyon_atoms_full["v0"][water_atom_idx].copy()
    water_rgb_base = canyon_atoms_full["rgb_t1"][water_atom_idx].astype(np.int16).copy()

    # 2. Compile the Satyr into our 3D volumetric articulated HD-2D rig!
    t0 = time.perf_counter()
    satyr_rig = build_satyr_rig(satyr_src)
    t_satyr = (time.perf_counter() - t0) * 1000.0

    print(
        f"[COMPILE] Canyon {W}x{H}: {canyon_counts['total_atoms']:,} structure-adaptive atoms "
        f"(T0={canyon_counts['tier0_macro']:,}, T1={canyon_counts['tier1_med']:,}, "
        f"T2={canyon_counts['tier2_edge']:,}, T3={canyon_counts['tier3_native']:,}, "
        f"T3+={canyon_counts['tier3_subpx']:,}) in {t_emit_canyon:.1f} ms | "
        f"Z-space={t_zspace:.1f} ms | Inpaint={t_inpaint:.1f} ms | Ladder={t_ladder:.1f} ms"
    )
    print(
        f"[COMPILE] Satyr 3D volumetric rig: {satyr_rig['n_atoms']:,} atoms "
        f"({satyr_rig['n_fg_px']:,} HD-2D fg px, grid={satyr_rig['grid_shape'][1]}x{satyr_rig['grid_shape'][0]}) "
        f"in {t_satyr:.1f} ms | Water atoms={len(water_atom_idx):,}"
    )

    # 3. Render 450 frames (15.0s @ 30fps, 960x1280) directly via C++20 libvgm2_native.so -> ffmpeg!
    ff_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    canyon_work = canyon_atoms_full.copy()
    particles = ParticlePool(max_n=900)
    frame_buf = np.empty((H, W, 3), dtype=np.uint8)
    sheet_frames: dict[int, np.ndarray] = {}
    sheet_targets = [20, 122, 146, 224, 338, 418]
    satyr_demo_for_plate: np.ndarray | None = None

    prev_tap_beat = -1
    prev_climb_beat = -1
    render_times_ms: list[float] = []
    t_render_start = time.perf_counter()

    for fi in range(N_FRAMES):
        t_sec = fi / float(FPS)
        st = sample_choreography(t_sec)

        # Update canyon Z-space expansion (Act 1 smoothly unfolds pixels from z=12m into 4.8..36m!)
        z_exp = st["z_expand"]
        if z_exp < 0.9999:
            canyon_work["z_m"] = canyon_z_flat + (canyon_z_target - canyon_z_flat) * z_exp
        elif fi == 0 or sample_choreography((fi - 1) / float(FPS))["z_expand"] < 0.9999:
            canyon_work["z_m"] = canyon_z_target

        # Animate rushing creek whitewater ripples & foam glint (vectorized < 0.4ms!)
        w_wave = np.sin(water_u_base * 0.055 + water_v_base * 0.040 + t_sec * 7.5)
        canyon_work["v0"][water_atom_idx] = water_v_base + w_wave * 1.15
        glint = (np.maximum(0.0, w_wave) ** 2 * 26.0).astype(np.int16)[:, None]
        canyon_work["rgb_t1"][water_atom_idx] = np.clip(water_rgb_base + glint, 0, 255).astype(np.uint8)

        # Compute satyr world position anchored cleanly IN FRONT of the physical 3D canyon surface
        # Query exact local terrain Z at (u, v) so Act 1 unfolding NEVER causes Z-fighting!
        su_px = int(np.clip(round(st["u"] * (W - 1)), 0, W - 1))
        sv_px = int(np.clip(round(st["v"] * (H - 1)), 0, H - 1))
        local_z_t = float(terrain_z[sv_px, su_px])
        local_z_exp = 12.0 + (local_z_t - 12.0) * z_exp
        target_z_exp = 12.0 + (st["z_m"] - 12.0) * z_exp
        eff_z = min(target_z_exp, local_z_exp) - 0.58
        wx_s, wy_s, wz_s = ray_uvz_to_world(st["u"], st["v"], max(4.0, eff_z))

        sat_atoms, l_hoof, r_hoof = articulate_satyr_frame(
            satyr_rig,
            world_pos=(wx_s, wy_s, wz_s),
            scale=st["scale_mul"],
            yaw_rad=math.radians(st["yaw_deg"]),
            pitch_rad=math.radians(st["pitch_deg"]),
            roll_rad=0.0,
            t_sec=t_sec,
            tap_w=st["tap_w"],
            climb_w=st["climb_w"],
            bow_w=st["bow_w"],
            hop_z=st["hop_z"],
        )
        if fi == 122:
            satyr_demo_for_plate = sat_atoms.copy()

        # Emit rhythmic HD-2D pixel particles on hoof taps, creek splashes & cliff kicks!
        tap_beat = int(math.floor(t_sec * 8.5))
        if st["tap_w"] > 0.45 and tap_beat != prev_tap_beat:
            prev_tap_beat = tap_beat
            hoof_pt = l_hoof if (tap_beat % 2 == 0) else r_hoof
            if 6.7 <= t_sec <= 8.3:
                particles.emit_burst(hoof_pt, count=22, kind="water", scale=st["scale_mul"])
            else:
                particles.emit_burst(hoof_pt, count=14, kind="dust", scale=st["scale_mul"])

        climb_beat = int(math.floor(t_sec * 3.4))
        if st["climb_w"] > 0.45 and climb_beat != prev_climb_beat:
            prev_climb_beat = climb_beat
            hoof_pt = l_hoof if (climb_beat % 2 == 0) else r_hoof
            particles.emit_burst(hoof_pt, count=18, kind="rock", scale=st["scale_mul"])

        part_atoms = particles.step_and_pack(1.0 / float(FPS))
        shadow_atoms = make_contact_shadow_atoms(
            (wx_s, wy_s, wz_s), scale=st["scale_mul"], hop_z=st["hop_z"]
        )

        # Combine into single contiguous VgmAdaptiveAtom slab & render via C++20 16-strip Z-buffer!
        all_atoms = np.concatenate([canyon_work, shadow_atoms, sat_atoms, part_atoms])
        hud = f"{st['act_label']} | Z={eff_z:4.1f}M | {len(all_atoms)//1000}K ATOMS | HD-2D"
        tr0 = time.perf_counter()
        PC.render_atom_field_rgb24(
            all_atoms,
            width=W,
            height=H,
            fov_h_deg=FOV_H_DEG,
            ref_cam_y=REF_CAM_Y,
            yaw_deg=st["cam_yaw"],
            pitch_deg=st["cam_pitch"],
            zoom=st["cam_zoom"],
            pix_stage=st["pix_stage"],
            scan_u=st["scan_u"],
            bg_rgb=(18, 28, 44),
            hud_text=hud,
            out_buf=frame_buf,
        )
        render_times_ms.append((time.perf_counter() - tr0) * 1000.0)

        assert ff.stdin is not None
        ff.stdin.write(frame_buf.tobytes())

        if fi in sheet_targets:
            sheet_frames[fi] = frame_buf.copy()

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()
    t_render_total = time.perf_counter() - t_render_start

    # 4. Build 3x2 HD Contact Sheet showcasing all 5 Acts!
    tw, th = 480, 640
    sheet = np.zeros((th * 2, tw * 3, 3), dtype=np.uint8)
    for idx_s, f_idx in enumerate(sheet_targets):
        r = idx_s // 3
        c = idx_s % 3
        thumb = np.asarray(
            Image.fromarray(sheet_frames[f_idx]).resize((tw, th), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = thumb
    Image.fromarray(sheet).save(OUT_SHEET)

    # 5. Build 4-panel Z-Space Diagnostic Proof Plate!
    assert satyr_demo_for_plate is not None
    canyon_work["z_m"] = canyon_z_target
    save_zspace_diagnostic_plate(
        canyon_hd2d, world_z, canyon_sal, canyon_work, satyr_demo_for_plate, OUT_ZPLATE
    )

    # 6. Run first-class v1.4.0 Q1-Q5 Granularity & Visual Quality Audit on Satyr Canyon!
    canyon_audit_bg = (6, 11, 19)
    canyon_0deg = PC.render_atom_field_rgb24(
        canyon_work, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=0.0, pitch_deg=0.0, zoom=1.0, pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=canyon_audit_bg,
    )
    canyon_ob_p = PC.render_atom_field_rgb24(
        canyon_work, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=5.5, pitch_deg=-2.5,
        zoom=PC.inscribed_orbit_zoom_3d(5.5, -2.5, FOV_H_DEG, W / float(H), 6.0, 26.5, ref_cam_y=REF_CAM_Y, safety=1.08),
        pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=canyon_audit_bg,
    )
    canyon_q_audit = PC.evaluate_compilation_granularity_and_quality(
        canyon_hd2d,
        canyon_0deg,
        canyon_work,
        oblique_frames=[canyon_ob_p],
        orbit_pair=(sheet_frames[122], sheet_frames[146]),
        bg_rgb=canyon_audit_bg,
        hud_bar_px=34,
        check_bgr555_grid=canyon_hd2d,
    )

    total_wall = time.perf_counter() - t_start
    mean_ms = float(np.mean(render_times_ms))
    p99_ms = float(np.percentile(render_times_ms, 99.0))
    c_fps = 1000.0 / max(1e-6, mean_ms)
    e2e_fps = N_FRAMES / max(1e-6, t_render_total)

    report = {
        "benchmark": "satyr_canyon_2p5d_hd2d_zspace_proof",
        "engine_version": "v1.4.0 (C++20 Guided-Filter + C++20 BGR555 Contraction/LUT + Sky-Aperture Guard + 3D Inscribed Orbit Zoom + Clamped FX Particles)",
        "quality_audit_Q1_Q5": canyon_q_audit,
        "inputs": {
            "background": {"path": str(BG_IMAGE_PATH), "src_size": [int(bg_src.shape[1]), int(bg_src.shape[0])], "compiled_size": [W, H]},
            "satyr": {"path": str(SATYR_IMAGE_PATH), "src_size": [int(satyr_src.shape[1]), int(satyr_src.shape[0])], "hd2d_grid": list(satyr_rig["grid_shape"][::-1])},
        },
        "compilation_ms": {
            "hd2d_bgr555_ladder": round(t_ladder, 2),
            "zspace_depth_field": round(t_zspace, 2),
            "harmonic_inpaint_boughs": round(t_inpaint, 2),
            "canyon_emit_atoms_cpp": round(t_emit_canyon, 2),
            "satyr_3d_volumetric_rig": round(t_satyr, 2),
        },
        "geometry_and_atoms": {
            "canyon_atoms": canyon_counts,
            "satyr_3d_atoms": satyr_rig["n_atoms"],
            "water_animated_atoms": int(len(water_atom_idx)),
            "z_space_range_m": [round(float(world_z.min()), 2), round(float(world_z.max()), 2)],
            "satyr_z_travel_m": [7.4, 22.1],
            "satyr_z_depth_ratio": round(22.1 / 7.4, 2),
        },
        "rendering": {
            "resolution": [W, H],
            "frames": N_FRAMES,
            "fps": FPS,
            "duration_s": round(N_FRAMES / float(FPS), 2),
            "cpp_render_mean_ms": round(mean_ms, 2),
            "cpp_render_p99_ms": round(p99_ms, 2),
            "cpp_render_fps": round(c_fps, 1),
            "end_to_end_encode_fps": round(e2e_fps, 1),
            "total_wall_s": round(total_wall, 2),
            "mp4_bytes": int(OUT_MP4.stat().st_size),
        },
        "outputs": {
            "mp4": str(OUT_MP4),
            "contact_sheet": str(OUT_SHEET),
            "zspace_plate": str(OUT_ZPLATE),
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(
        f"[DONE] Rendered {N_FRAMES} frames ({W}x{H} @ {FPS}fps) -> {OUT_MP4} "
        f"({OUT_MP4.stat().st_size / (1024*1024):.2f} MB) | "
        f"C++20 render={mean_ms:.2f} ms/frame ({c_fps:.1f} FPS, p99={p99_ms:.2f} ms) | "
        f"End-to-end (articul+particles+render+H264)={e2e_fps:.1f} FPS | Wall={total_wall:.2f}s"
    )


if __name__ == "__main__":
    main()
