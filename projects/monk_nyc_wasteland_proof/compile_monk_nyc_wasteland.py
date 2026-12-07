#!/usr/bin/env python3
"""
Monk NYC -> DBZ/Akira Flash -> Wasteland 2.5D HD-2D Z-Space Benchmark
=====================================================================
Compiles THREE distinct assets directly through vgm_core/pixel_canvas.py +
libvgm2_native.so (ZERO custom C++ compilation required!):

  1. Real-World NYC Street Photo (2000x2000) -> art-style normalized via
     edge-preserving Guided-Filter pixel flattening (`flatten_photo_for_pixel_art`)
     + vectorized 15-bit BGR555 LUT quantizer (`photo_safe=True`, avoiding
     catastrophic foliage/brick pixel saturation!) -> expanded into true
     one-point-perspective 3D urban-canyon Z-space (5.2m..64m).
  2. Orange-Robed Monk (`monk.png`) -> surgically segmented (halo + dark-brown
     head + black beard + saffron orange robes + praying hands), extruded via
     C++20 Meijster L2 EDT + Jacobi Poisson dome into an airtight 3-layer
     volumetric 3D rig at real-world human street scale.
  3. Wasteland Seed Image -> clean border trim + identical edge-preserving
     pixel flattening + BGR555 palette unification -> expanded into true 3D
     scorched-earth & storm-cloud Z-space (5.5m..64m).

Choreographs a 15-second (450-frame @ 30fps, 1024x1024) 5-Act sequence:
  - Act 1: Style-flattened HD-2D compile + NYC 3D Z-space expansion (Monk at street scale)
  - Act 2: Mid-street levitation + DBZ Ki aura + Akira telekinetic street gravity lift
  - Act 3: Impact flash + expanding 3D spherical Akira white-gold energy dome that
           vaporizes Manhattan in true 3D radial Z-order (crosswalk -> tenements -> WTC)
  - Act 4: Blinding flash decay revealing the 3D Z-space Wasteland & rolling dust ring
  - Act 5: Serene Monk descent over the scorched wasteland + wide 3D parallax orbit
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
sys.path.insert(0, str(REPO_ROOT))
import vgm_core.pixel_canvas as PC

MONK_IMAGE_PATH = Path("/home/bill/Documents/Projects/stopmo_studio/assets/discord_cast/renders/monk.png")
NYC_IMAGE_PATH = Path(
    "/home/bill/.t3/userdata/attachments/"
    "e9353c9f-538e-4ef8-9469-ab4dc26bf1ae-a1251c2e-ece1-4882-948f-c719ef7ce44a.png"
)
WASTELAND_IMAGE_PATH = Path(
    "/home/bill/.t3/userdata/attachments/"
    "e9353c9f-538e-4ef8-9469-ab4dc26bf1ae-5435613f-aee5-4c93-a224-44cca1476ea4.png"
)

OUT_DIR = REPO_ROOT / "out"
OUT_MP4 = OUT_DIR / "monk_nyc_akira_wasteland.mp4"
OUT_SHEET = OUT_DIR / "monk_nyc_wasteland_proof_sheet.png"
OUT_ZPLATE = OUT_DIR / "monk_nyc_wasteland_zspace_plate.png"
OUT_JSON = OUT_DIR / "monk_nyc_wasteland_benchmark_proof.json"

# 1:1 Square HD (exact native aspect ratio of NYC 2000x2000 & Wasteland 1000x1000!)
W, H = 1024, 1024
FPS = 30
N_FRAMES = 450  # 15.0 seconds
FOV_H_DEG = 52.0
REF_CAM_Y = -14.0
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
    out = img.astype(np.float32, copy=True)
    if radius <= 0:
        return out
    k = 2 * radius + 1
    for _ in range(passes):
        pad_x = np.pad(out, ((0, 0), (radius, radius)), mode="edge")
        cs = np.cumsum(pad_x, axis=1, dtype=np.float64)
        cs = np.pad(cs, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
        out = ((cs[:, k:] - cs[:, :-k]) / float(k)).astype(np.float32)
        pad_y = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        cs = np.cumsum(pad_y, axis=0, dtype=np.float64)
        cs = np.pad(cs, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
        out = ((cs[k:, :] - cs[:-k, :]) / float(k)).astype(np.float32)
    return out


def ray_uvz_to_world(u: float, v: float, z_m: float) -> tuple[float, float, float]:
    wx = z_m * (u * W - CX_PX) * INV_FX
    wy = REF_CAM_Y + z_m
    wz = -z_m * (v * H - CY_PX) * INV_FX
    return wx, wy, wz


def atoms_to_world_xyz(atoms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = atoms["z_m"].astype(np.float32)
    wx = z * (atoms["u0"].astype(np.float32) - np.float32(CX_PX)) * np.float32(INV_FX)
    wy = np.float32(REF_CAM_Y) + z
    wz = -z * (atoms["v0"].astype(np.float32) - np.float32(CY_PX)) * np.float32(INV_FX)
    return wx, wy, wz


def world_to_ray_uvz_vec(
    wx: np.ndarray, wy: np.ndarray, wz: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_m = np.maximum(0.65, wy - np.float32(REF_CAM_Y)).astype(np.float32)
    inv_z = (np.float32(FX_PX) / z_m).astype(np.float32)
    u0 = (np.float32(CX_PX) + wx * inv_z).astype(np.float32)
    v0 = (np.float32(CY_PX) - wz * inv_z).astype(np.float32)
    return u0, v0, z_m


def compute_salience_u8(rgb: np.ndarray) -> np.ndarray:
    """Clean edge salience on flattened RW/illustrated images."""
    rf = rgb.astype(np.float32)
    luma = 0.299 * rf[..., 0] + 0.587 * rf[..., 1] + 0.114 * rf[..., 2]
    p = np.pad(luma, 1, mode="edge")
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
    g = np.hypot(gx, gy)
    p98 = float(np.percentile(g, 98.5)) + 1e-5
    return np.clip(g * (230.0 / p98), 0.0, 255.0).astype(np.uint8)


def flatten_and_quantize_rw(
    rgb: np.ndarray,
    *,
    radius: int = 5,
    eps: float = 0.018,
    passes: int = 2,
    sat_scale: float = 0.86,
    sat_cap: float = 0.68,
    luma_levels: int = 12,
    n_colors: int = 56,
    dither_strength: float = 0.10,
) -> dict[str, Any]:
    """Normalize RW photo art style via edge-preserving pixel flattening + fast photo-safe BGR555 ladder.

    Avoids catastrophic saturation & noisy foliage/brick stipple while matching the clean
    matte cel/illustrated look of the Monk!
    """
    t0 = time.perf_counter()
    flat_rgb = PC.flatten_photo_for_pixel_art(
        rgb,
        radius=radius,
        eps=eps,
        passes=passes,
        sat_scale=sat_scale,
        sat_cap=sat_cap,
        luma_levels=luma_levels,
    )
    t_flat = (time.perf_counter() - t0) * 1000.0

    # Add subtle crisp architectural ink-edge accent (anime/cel background style!)
    sal_u8 = compute_salience_u8(flat_rgb)
    ink_w = np.clip((sal_u8.astype(np.float32) - 145.0) / 110.0, 0.0, 1.0)[..., None] * 0.24
    flat_inked = np.clip(flat_rgb.astype(np.float32) * (1.0 - ink_w), 0, 255).astype(np.uint8)

    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    ladder = PC.build_bgr555_fidelity_ladder(
        flat_inked,
        tiers=[
            {"name": "hd2d", "width": w // 2, "height": h // 2, "n_colors": n_colors, "dither_strength": dither_strength, "outline_rgb": None},
            {"name": "t2", "width": w // 4, "height": h // 4, "n_colors": 32, "dither_strength": 0.18, "outline_rgb": None},
            {"name": "t3", "width": w // 6, "height": h // 6, "n_colors": 16, "dither_strength": 0.24, "outline_rgb": None},
        ],
        outline_rgb=None,
        photo_safe=True,
    )
    t_quant = (time.perf_counter() - t0) * 1000.0

    return {
        "flat_rgb": flat_inked,
        "rgb_hd2d": ladder["tiers"]["hd2d"]["rgb_upsampled"],
        "rgb_t2": ladder["tiers"]["t2"]["rgb_upsampled"],
        "rgb_t3": ladder["tiers"]["t3"]["rgb_upsampled"],
        "sal_u8": sal_u8,
        "t_flat_ms": t_flat,
        "t_quant_ms": t_quant,
    }


def build_nyc_zspace(nyc_rgb: np.ndarray) -> np.ndarray:
    """Expand the 1024x1024 NYC one-point street photo into true 3D urban-canyon Z-space.

    Geometry of the Lower Manhattan / Chinatown street canyon:
      - Vanishing point right at (u_vp = 0.495, v_vp = 0.495)
      - Central street asphalt & yellow cabs recede smoothly: 6.2m (crosswalk) -> 36m (vanishing point)
      - Left & right brick tenement facades form true vertical canyon walls receding from 5.2m -> 35m!
      - Midground low-rise housing & rooftops: 36m..44m
      - Distant skyscraper skyline (One WTC, Municipal Bldg, towers): 48m..58m
      - Bright sunlit sky: 64m
    """
    h, w = nyc_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)

    rf = nyc_rgb[..., 0].astype(np.float32)
    gf = nyc_rgb[..., 1].astype(np.float32)
    bf = nyc_rgb[..., 2].astype(np.float32)
    luma = 0.299 * rf + 0.587 * gf + 0.114 * bf
    sat = (np.maximum(np.maximum(rf, gf), bf) - np.minimum(np.minimum(rf, gf), bf)) / np.maximum(
        1.0, np.maximum(np.maximum(rf, gf), bf)
    )

    # 1. Perspective street floor depth (below horizon v = 0.495)
    # Clean physical 4.2x urban-canyon depth envelope [6.8m..28.5m] -> rich 3D parallax with 0% border void!
    dv_floor = np.maximum(0.055, v - 0.440)
    z_floor = np.clip(3.9 / dv_floor + 0.5, 6.8, 22.5).astype(np.float32)

    # 2. Left & right tenement canyon wall planes!
    u_left_curb = 0.465 - np.maximum(0.0, v - 0.495) * 0.54
    u_right_curb = 0.535 + np.maximum(0.0, v - 0.495) * 0.47

    du_left = np.maximum(0.065, 0.485 - u)
    du_right = np.maximum(0.065, u - 0.515)
    z_left_wall = np.clip(3.5 / du_left, 6.8, 22.0).astype(np.float32)
    z_right_wall = np.clip(3.5 / du_right, 6.8, 22.0).astype(np.float32)

    v_left_roof = 0.455 + np.clip(0.45 - u, 0.0, 0.45) * 0.06
    v_right_roof = 0.455 + np.clip(u - 0.55, 0.0, 0.45) * 0.06

    z_canyon = z_floor.copy()
    lw_w = np.clip((u_left_curb - u) / 0.025, 0.0, 1.0) * np.clip((v - (v_left_roof - 0.02)) / 0.03, 0.0, 1.0)
    z_canyon = z_canyon * (1.0 - lw_w) + np.minimum(z_canyon, z_left_wall) * lw_w

    rw_w = np.clip((u - u_right_curb) / 0.025, 0.0, 1.0) * np.clip((v - (v_right_roof - 0.02)) / 0.03, 0.0, 1.0)
    z_canyon = z_canyon * (1.0 - rw_w) + np.minimum(z_canyon, z_right_wall) * rw_w

    # 3. Midground housing blocks & Manhattan skyscrapers above the canyon roofline (v < 0.46)
    sky_mask = (v < 0.38) & (luma > 232.0) & (sat < 0.16)
    z_upper = np.where(
        v < 0.34,
        24.5 + (0.34 - v) * 8.0,    # Skyscrapers: 24.5m..27.2m
        22.0 + (0.46 - v) * 20.8,   # Midground housing transition: 22.0m..24.5m
    ).astype(np.float32)
    upper_w = np.clip((0.465 - v) / 0.045, 0.0, 1.0)
    z_canyon = z_canyon * (1.0 - upper_w) + z_upper * upper_w

    luma_s = box_blur_f32(luma, 9, 2)
    arch_rel = np.clip((luma_s - luma) / 90.0, -0.55, 0.55)
    z_canyon -= arch_rel * np.where(v > 0.46, 0.38, 0.45)

    z_smooth = PC.smooth_world_depth_seams(z_canyon, sky_mask, passes=5)
    sky_clean = box_blur_f32(sky_mask.astype(np.float32), 2, 1) > 0.35
    z_smooth[sky_clean] = 28.5
    return z_smooth.astype(np.float32)


def build_wasteland_zspace(waste_rgb: np.ndarray) -> np.ndarray:
    """Expand the 1024x1024 scorched wasteland seed into true 3D ground + storm-cloud Z-space."""
    h, w = waste_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)

    rf = waste_rgb[..., 0].astype(np.float32)
    gf = waste_rgb[..., 1].astype(np.float32)
    bf = waste_rgb[..., 2].astype(np.float32)
    luma = 0.299 * rf + 0.587 * gf + 0.114 * bf

    # Clean 3.8x desert-horizon depth envelope [7.0m..26.5m] -> rich ground recession + 0% lateral border walls!
    dv_g = np.maximum(0.060, v - 0.415)
    z_ground = np.clip(4.0 / dv_g + 0.3, 7.0, 23.0).astype(np.float32)

    z_sky = (23.2 + np.clip(0.48 - v, 0.0, 0.48) * 6.5).astype(np.float32)
    cloud_near = np.clip((180.0 - luma) / 140.0, 0.0, 1.0) * np.clip((0.46 - v) / 0.22, 0.0, 1.0)
    z_sky -= cloud_near * 2.2

    sky_w = np.clip((0.485 - v) / 0.035, 0.0, 1.0)
    z_w = z_ground * (1.0 - sky_w) + z_sky * sky_w

    luma_s = box_blur_f32(luma, 12, 2)
    ground_rel = np.clip((luma - luma_s) / 75.0, -0.8, 0.8)
    z_w -= (1.0 - sky_w) * ground_rel * 0.45

    shelf = np.exp(-(((u - 0.92) / 0.12) ** 2 + ((v - 0.61) / 0.06) ** 2))
    z_w -= shelf * 1.1

    return PC.smooth_world_depth_seams(z_w, np.zeros((h, w), dtype=bool), passes=5).astype(np.float32)


def build_monk_rig(monk_src_rgb: np.ndarray) -> dict[str, Any]:
    """Surgically segment the orange-robed Monk + glowing halo and build a 3-layer volumetric 3D rig."""
    roi = monk_src_rgb[65:955, 295:785]
    rh, rw = roi.shape[:2]
    rf, gf, bf = roi[..., 0].astype(np.float32), roi[..., 1].astype(np.float32), roi[..., 2].astype(np.float32)
    luma = 0.299 * rf + 0.587 * gf + 0.114 * bf
    chroma = np.maximum(np.maximum(rf, gf), bf) - np.minimum(np.minimum(rf, gf), bf)
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)

    # Smooth elliptical beard region + vivid orange robes + warm skin + glowing halo + shoes
    beard_ell = (((xx - 245.0) / 100.0) ** 2 + ((yy - 322.0) / 56.0) ** 2) <= 1.0
    shoes_ell = (yy >= 835.0) & (yy <= 872.0) & (np.abs(xx - 245.0) <= 95.0)
    fg_raw = (
        (luma > 85.0)
        | ((chroma >= 32.0) & ((rf - bf) >= 28.0))
        | ((yy < 590.0) & ((rf - bf) >= 7.0) & (chroma >= 9.0))
        | (beard_ell & (luma < 15.5))
        | (shoes_ell & (luma < 32.0))
    )
    fg_raw[:25, :35] = False

    # Fill internal holes cleanly via border 4-neighbor BFS
    bg_vis = np.zeros((rh, rw), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(rw):
        if not fg_raw[0, x]:
            bg_vis[0, x] = True
            q.append((0, x))
        if not fg_raw[rh - 1, x]:
            bg_vis[rh - 1, x] = True
            q.append((rh - 1, x))
    for y in range(rh):
        if not fg_raw[y, 0]:
            bg_vis[y, 0] = True
            q.append((y, 0))
        if not fg_raw[y, rw - 1]:
            bg_vis[y, rw - 1] = True
            q.append((y, rw - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < rh and 0 <= nx < rw and not bg_vis[ny, nx] and not fg_raw[ny, nx]:
                bg_vis[ny, nx] = True
                q.append((ny, nx))
    fg = ~bg_vis

    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = roi[y0:y1, x0:x1]
    crop_mask = fg[y0:y1, x0:x1]
    ch, cw = crop_rgb.shape[:2]

    # Crisp 2.5D HD-2D sprite resolution (96 x 204) matching flattened NYC/Wasteland pixel grid!
    grid_h = 200
    grid_w = max(48, int(round(grid_h * (cw / float(ch)))))
    rgb_sm = np.asarray(
        Image.fromarray(crop_rgb).resize((grid_w, grid_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    mask_sm = (
        np.asarray(
            Image.fromarray(crop_mask.astype(np.uint8) * 255).resize((grid_w, grid_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        >= 128
    )

    # C++20 Meijster L2 EDT + Jacobi Poisson dome for true 3D sculptural roundness!
    relief = PC.synthesize_silhouette_relief_depth(rgb_sm, mask_sm, poisson_iters=48)
    edt_r = np.sqrt(relief["edt_sq"].astype(np.float32))
    dome = relief["dome_norm"]

    # Crisp 1-px cel-ink outline matching the flattened RW NYC/Wasteland!
    rim_mask = mask_sm & (edt_r <= 1.4)
    rgb_cel = rgb_sm.copy()
    rgb_cel[rim_mask] = (rgb_cel[rim_mask].astype(np.int32) * 52 // 100).astype(np.uint8)

    # Quantize Monk through fast BGR555 palette with bimodal_snap=0.35 so tiny white eye glints stay razor-crisp!
    sal_m = compute_salience_u8(rgb_cel)
    m_lad = PC.build_bgr555_fidelity_ladder(
        rgb_cel,
        tiers=[
            {"name": "t1", "width": grid_w, "height": grid_h, "n_colors": 48, "dither_strength": 0.06, "bimodal_snap": 0.35, "sat_boost": 1.05, "contrast": 1.04, "outline_rgb": None},
            {"name": "t2", "width": max(24, grid_w * 2 // 3), "height": max(24, grid_h * 2 // 3), "n_colors": 24, "dither_strength": 0.12, "bimodal_snap": 0.35, "outline_rgb": None},
            {"name": "t3", "width": max(16, grid_w // 2), "height": max(16, grid_h // 2), "n_colors": 16, "dither_strength": 0.18, "bimodal_snap": 0.30, "outline_rgb": None},
        ],
        fg_mask=mask_sm,
        outline_rgb=None,
        photo_safe=True,
    )
    rgb_hd2d = m_lad["tiers"]["t1"]["rgb_upsampled"]
    rgb_t2 = m_lad["tiers"]["t2"]["rgb_upsampled"]
    rgb_t3 = m_lad["tiers"]["t3"]["rgb_upsampled"]

    # Identify anatomical zones (0=Halo, 1=Head+Beard, 2=Orange Robe+Hands)
    gy, gx = np.mgrid[0:grid_h, 0:grid_w].astype(np.float32)
    gv = gy / float(grid_h)
    lum_sm = 0.299 * rgb_sm[..., 0] + 0.587 * rgb_sm[..., 1] + 0.114 * rgb_sm[..., 2]
    part_map = np.full((grid_h, grid_w), 2, dtype=np.uint8)
    part_map[gv < 0.43] = 1
    part_map[(gv < 0.18) & (lum_sm > 120.0)] = 0  # Glowing halo!

    # Local 3D metric coordinates (human scale height H_MONK = 1.65 m, feet at lz = 0!)
    H_MONK = 1.65
    px_to_m = H_MONK / float(grid_h)
    fg_y, fg_x = np.where(mask_sm)
    center_x = grid_w * 0.5

    lx_b = ((fg_x.astype(np.float32) - center_x) * px_to_m).astype(np.float32)
    lz_b = ((float(grid_h - 1) - fg_y.astype(np.float32)) * px_to_m).astype(np.float32)
    dome_fg = dome[fg_y, fg_x]
    part_fg = part_map[fg_y, fg_x]
    sal_fg = sal_m[fg_y, fg_x]

    # Plump, sculptural 3D monk silhouette (halo thinner, head & belly rounder!)
    thick_m = np.where(
        part_fg == 0,
        0.04,
        0.05 + 0.24 * np.sqrt(np.clip(dome_fg, 0.0, 1.0)),
    ).astype(np.float32)

    c_hd_f = rgb_cel[fg_y, fg_x]
    c_t1_f = rgb_hd2d[fg_y, fg_x]
    c_t2_f = rgb_t2[fg_y, fg_x]
    c_t3_f = rgb_t3[fg_y, fg_x]

    # Shaded back & airtight core plane
    back_mul = np.where(part_fg == 0, 1.0, 0.78).astype(np.float32)[:, None]
    c_hd_b = np.clip(c_hd_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)
    c_t1_b = np.clip(c_t1_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)
    c_t2_b = np.clip(c_t2_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)
    c_t3_b = np.clip(c_t3_f.astype(np.float32) * back_mul, 0, 255).astype(np.uint8)

    c_hd_c = np.clip(c_hd_f.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
    c_t1_c = np.clip(c_t1_f.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
    c_t2_c = np.clip(c_t2_f.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
    c_t3_c = np.clip(c_t3_f.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)

    lx = np.concatenate([lx_b, lx_b, lx_b])
    ly = np.concatenate([-thick_m, thick_m, np.zeros(len(lx_b), dtype=np.float32)])
    lz = np.concatenate([lz_b, lz_b, lz_b])
    part = np.concatenate([part_fg, part_fg, part_fg])
    sal = np.concatenate([sal_fg, sal_fg, sal_fg])

    n_m = len(lx)
    tmpl = np.zeros(n_m, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    tmpl["tier"] = 3
    tmpl["layer_id"] = 1
    tmpl["cluster_id"] = part
    tmpl["i8_hash"] = ((np.arange(n_m, dtype=np.uint32) * 97) & 0xFF).astype(np.uint8)
    tmpl["salience"] = sal
    tmpl["rgb_hd"] = np.concatenate([c_hd_f, c_hd_b, c_hd_c], axis=0)
    tmpl["rgb_t1"] = np.concatenate([c_t1_f, c_t1_b, c_t1_c], axis=0)
    tmpl["rgb_t2"] = np.concatenate([c_t2_f, c_t2_b, c_t2_c], axis=0)
    tmpl["rgb_t3"] = np.concatenate([c_t3_f, c_t3_b, c_t3_c], axis=0)

    return {
        "tmpl": tmpl,
        "lx": lx,
        "ly": ly,
        "lz": lz,
        "part": part,
        "px_to_m": px_to_m,
        "height_m": H_MONK,
        "n_atoms": int(n_m),
        "n_fg_px": int(mask_sm.sum()),
        "grid_shape": (grid_h, grid_w),
    }


def articulate_monk_frame(
    rig: dict[str, Any],
    *,
    world_pos: tuple[float, float, float],
    scale: float,
    yaw_rad: float,
    t_sec: float,
    charge_w: float,
    flash_glow: float,
) -> np.ndarray:
    """Pose the levitating volumetric Monk with gentle robe billow, halo flare & golden Ki rim!"""
    lx = rig["lx"].copy()
    ly = rig["ly"].copy()
    lz = rig["lz"].copy()
    part = rig["part"]

    # Subtle psychic wind billowing the lower orange robes during Ki charge-up!
    if charge_w > 0.01:
        robe_sel = (part == 2) & (lz < 0.72)
        billow_w = np.clip((0.72 - lz[robe_sel]) / 0.72, 0.0, 1.0) * charge_w
        wave = np.sin(t_sec * 18.0 + lx[robe_sel] * 9.0 + lz[robe_sel] * 6.0)
        lx[robe_sel] *= 1.0 + 0.07 * billow_w * (0.6 + 0.4 * wave)
        ly[robe_sel] += 0.035 * billow_w * wave

    # Halo lifts slightly & pulses during levitation/charge!
    halo_sel = part == 0
    if np.any(halo_sel):
        lz[halo_sel] += 0.045 * charge_w + 0.015 * math.sin(t_sec * 4.5)
        h_sc = 1.0 + 0.14 * charge_w + 0.10 * flash_glow
        lx[halo_sel] *= h_sc

    lx *= scale
    ly *= scale
    lz *= scale

    if abs(yaw_rad) > 1e-5:
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        lx, ly = lx * c - ly * s, lx * s + ly * c

    wx = lx + world_pos[0]
    wy = ly + world_pos[1]
    wz = lz + world_pos[2]

    u0, v0, z_m = world_to_ray_uvz_vec(wx, wy, wz)
    world_half = rig["px_to_m"] * scale * 0.78
    half_px = np.clip(world_half * (FX_PX / z_m), 0.75, 4.5).astype(np.float32)

    out = rig["tmpl"].copy()
    out["u0"] = u0
    out["v0"] = v0
    out["z_m"] = z_m
    out["half_w"] = half_px
    out["half_h"] = half_px

    # Golden DBZ Ki rim glow & supernova halo brightening during charge-up & flash!
    if charge_w > 0.02 or flash_glow > 0.02:
        glow = min(1.0, charge_w * 0.32 + flash_glow * 0.75)
        c1 = out["rgb_t1"].astype(np.float32)
        c1 = c1 * (1.0 - glow * 0.55) + np.array([255.0, 232.0, 148.0], dtype=np.float32) * (glow * 0.55)
        # Halo goes pure blazing white-gold!
        c1[halo_sel] = np.clip(c1[halo_sel] + np.array([140.0, 140.0, 120.0]) * (charge_w + flash_glow), 0, 255)
        c1_u8 = np.clip(c1, 0, 255).astype(np.uint8)
        out["rgb_t1"] = c1_u8
        out["rgb_hd"] = c1_u8
    return out


def make_ki_aura_and_dome_atoms(
    center_xyz: tuple[float, float, float],
    *,
    t_sec: float,
    charge_w: float,
    dome_radius: float,
    dome_alpha: float,
    dust_ring_r: float,
    dust_ring_alpha: float,
    ground_z_w: float,
) -> np.ndarray:
    """Synthesize pure 3D volumetric DBZ Ki aura streaks, Akira expanding dome, and wasteland shockwave ring!"""
    chunks: list[np.ndarray] = []

    # 1. DBZ Golden Ki Aura flanking & rising BEHIND the levitating Monk (so his face, halo & robes
    # stay 100% crisp and heroic in front of the blazing golden flame plume!) + sparse front Ki sparks!
    if charge_w > 0.02:
        n_aura = int(1400 * charge_w)
        idx = np.arange(n_aura, dtype=np.float32) + np.float32(1.0)
        u_a = (idx * np.float32(0.7548776662)) % np.float32(1.0)
        u_h = (idx * np.float32(0.5698402909) + np.float32(t_sec * 1.65)) % np.float32(1.0)
        u_r = (idx * np.float32(0.6180339887)) % np.float32(1.0)
        ang = u_a * np.float32(2.0 * math.pi) + np.float32(t_sec * (3.2 + 3.5 * charge_w))
        # Tapered DBZ flame silhouette hugging the Monk's flanks (wide near feet, tapering above halo!)
        rad = (np.float32(0.62) + u_r * np.float32(0.72 * charge_w)) * (np.float32(1.12) - u_h * np.float32(0.58))
        wx = center_xyz[0] + np.cos(ang) * rad
        # Place 92% of flames behind the Monk's midplane (+0.32m), leaving only 8% tiny front sparks!
        is_front_spark = (idx.astype(np.int32) % 13) == 0
        wy = center_xyz[1] + np.where(
            is_front_spark,
            -np.float32(0.38) - np.abs(np.sin(ang)) * np.float32(0.35),
            np.float32(0.28) + np.abs(np.sin(ang)) * rad * np.float32(0.55),
        )
        wz = center_xyz[2] - np.float32(1.05) + u_h * np.float32(2.6 + 1.1 * charge_w)

        u0, v0, z_m = world_to_ray_uvz_vec(wx, wy, wz)
        hw = np.where(
            is_front_spark,
            PC.clamp_particle_half_px(0.014, z_m, FX_PX, min_px=0.85, max_px=1.9),
            PC.clamp_particle_half_px(0.016 + 0.012 * charge_w, z_m, FX_PX, min_px=0.95, max_px=2.3),
        ).astype(np.float32)
        hh = np.where(is_front_spark, hw * np.float32(1.35), hw * np.float32(2.25)).astype(np.float32)
        a = np.zeros(n_aura, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
        a["u0"] = u0
        a["v0"] = v0
        a["z_m"] = z_m
        a["half_w"] = hw
        a["half_h"] = hh
        a["tier"] = 3
        a["layer_id"] = 3
        a["salience"] = 255
        core_w = np.clip(1.0 - u_r, 0.0, 1.0)[:, None]
        rgb = (
            np.array([255.0, 156.0, 32.0], dtype=np.float32) * (1.0 - core_w)
            + np.array([255.0, 250.0, 212.0], dtype=np.float32) * core_w
        )
        rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
        a["rgb_hd"] = rgb_u8
        a["rgb_t1"] = rgb_u8
        a["rgb_t2"] = rgb_u8
        a["rgb_t3"] = rgb_u8
        chunks.append(a)

        # Akira telekinetic levitating street pebbles & asphalt chunks rising cleanly off the road!
        n_deb = int(420 * charge_w)
        if n_deb > 0:
            di = np.arange(n_deb, dtype=np.float32) + np.float32(7.0)
            da = ((di * np.float32(0.3819660113)) % np.float32(1.0)) * np.float32(2.0 * math.pi)
            dr = np.float32(0.9) + ((di * np.float32(0.6180339887)) % np.float32(1.0)) * np.float32(4.2)
            dh = ((di * np.float32(0.4142135623) + np.float32(t_sec * 0.28)) % np.float32(1.0)) * np.float32(4.2 * charge_w)
            wx_d = center_xyz[0] + np.cos(da) * dr
            wy_d = center_xyz[1] + np.sin(da) * dr * np.float32(0.85)
            wz_d = ground_z_w + np.float32(0.15) + dh
            u0, v0, z_m = world_to_ray_uvz_vec(wx_d, wy_d, wz_d)
            hw = PC.clamp_particle_half_px(0.028 + (di % 3) * 0.010, z_m, FX_PX, min_px=0.95, max_px=2.4)
            db = np.zeros(n_deb, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
            db["u0"] = u0
            db["v0"] = v0
            db["z_m"] = z_m
            db["half_w"] = hw
            db["half_h"] = hw * np.float32(0.8)
            db["tier"] = 3
            db["layer_id"] = 3
            db["salience"] = 220
            # Dark asphalt & warm brick debris rim-lit by golden Ki!
            c_idx = (di.astype(np.int32) % 3)
            pal_d = np.array([[72, 68, 66], [136, 84, 58], [184, 152, 96]], dtype=np.uint8)
            col_d = pal_d[c_idx]
            db["rgb_hd"] = col_d
            db["rgb_t1"] = col_d
            db["rgb_t2"] = col_d
            db["rgb_t3"] = col_d
            chunks.append(db)

        # Blazing pinpoint Akira Singularity Core right at the Monk's chest/hands!
        if charge_w > 0.35:
            n_orb = 1400
            oi = np.arange(n_orb, dtype=np.float32)
            oz = 1.0 - 2.0 * (oi + 0.5) / float(n_orb)
            or_xy = np.sqrt(np.maximum(0.0, 1.0 - oz * oz))
            oa = oi * 2.3999632 + t_sec * 8.0
            r_orb = 0.14 + 0.34 * ((charge_w - 0.35) / 0.65) ** 1.6
            wx_o = center_xyz[0] + np.cos(oa) * or_xy * r_orb
            wy_o = center_xyz[1] - 0.35 + np.sin(oa) * or_xy * r_orb
            wz_o = center_xyz[2] + 0.05 + oz * r_orb
            u0, v0, z_m = world_to_ray_uvz_vec(wx_o, wy_o, wz_o)
            hw = np.clip(0.028 * (FX_PX / z_m), 1.1, 4.5).astype(np.float32)
            orb = np.zeros(n_orb, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
            orb["u0"] = u0
            orb["v0"] = v0
            orb["z_m"] = z_m
            orb["half_w"] = hw
            orb["half_h"] = hw
            orb["tier"] = 3
            orb["layer_id"] = 3
            orb["salience"] = 255
            orb["rgb_hd"] = (255, 252, 232)
            orb["rgb_t1"] = (255, 252, 232)
            orb["rgb_t2"] = (255, 252, 232)
            orb["rgb_t3"] = (255, 252, 232)
            chunks.append(orb)

    # 2. Analytic 3D Akira Flash Dome is now rendered directly inside C++20 render_atom_field_rgb24
    #    via exact ray-sphere Z-buffering (`flash_dome_radius_m`, `flash_engulf_t`) -> 0 checkerboard porosity,
    #    0 hero Z-bisection, and p99 < 13 ms (replaces the old 22,000-atom porous Fibonacci sphere!).
    _ = (dome_radius, dome_alpha)

    # 3. Wasteland Rolling Shockwave Dust Ring + Drifting Glowing Ash Embers (Acts 4-5!)
    if dust_ring_alpha > 0.02:
        n_ring = 3200
        ri = np.arange(n_ring, dtype=np.float32)
        ra = ri * 2.3999632 + t_sec * 0.4
        r_j = dust_ring_r + ((ri % 37.0) / 37.0 - 0.5) * (1.8 + dust_ring_r * 0.14)
        wx_r = center_xyz[0] + np.cos(ra) * r_j
        wy_r = center_xyz[1] + np.sin(ra) * r_j
        wz_r = ground_z_w + 0.15 + np.abs(np.sin(ri * 1.7)) * (0.65 + dust_ring_alpha * 1.4)
        valid = (wy_r - REF_CAM_Y) > 1.2
        if np.any(valid):
            u0, v0, z_m = world_to_ray_uvz_vec(wx_r[valid], wy_r[valid], wz_r[valid])
            hw = np.clip(0.11 * (FX_PX / z_m), 1.2, 6.0).astype(np.float32)
            rg = np.zeros(int(valid.sum()), dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
            rg["u0"] = u0
            rg["v0"] = v0
            rg["z_m"] = z_m
            rg["half_w"] = hw
            rg["half_h"] = hw * 0.75
            rg["tier"] = 2
            rg["layer_id"] = 3
            rg["salience"] = 200
            # Warm sunlit ash-gold dust cloud matching wasteland palette!
            hot = ((ri[valid] % 11.0) < 2.0)[:, None]
            col = np.where(
                hot,
                np.array([248, 176, 72], dtype=np.uint8),
                np.array([152, 136, 112], dtype=np.uint8),
            )
            rg["rgb_hd"] = col
            rg["rgb_t1"] = col
            rg["rgb_t2"] = col
            rg["rgb_t3"] = col
            chunks.append(rg)

    if not chunks:
        return np.zeros(0, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    return np.concatenate(chunks)


def make_wasteland_embers(t_sec: float, intensity: float) -> np.ndarray:
    """Floating glowing orange ash embers distributed organically across 3D Z-space via irrational R3 sequence."""
    if intensity <= 0.02:
        return np.zeros(0, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    n = 480
    idx = np.arange(n, dtype=np.float32) + np.float32(1.0)
    # 3D R-sequence irrational bases (zero rational banding!)
    h1 = ((idx * np.float32(0.8191725134)) % np.float32(1.0)) - np.float32(0.5)
    h2 = (idx * np.float32(0.6710436067)) % np.float32(1.0)
    h3 = (idx * np.float32(0.5497004779)) % np.float32(1.0)
    z_m = np.float32(6.5) + h2 * np.float32(26.0)
    wx = h1 * z_m * np.float32(0.92) + np.sin(np.float32(t_sec * 1.4) + idx * np.float32(0.73)) * np.float32(0.55)
    wy = np.float32(REF_CAM_Y) + z_m
    wz = np.float32(-4.4) + ((h3 + np.float32(t_sec) * (np.float32(0.09) + np.float32(0.05) * (idx % np.float32(3.0)))) % np.float32(1.0)) * np.float32(9.8)
    u0, v0, z_out = world_to_ray_uvz_vec(wx, wy, wz)
    hw = PC.clamp_particle_half_px(
        0.018 + 0.012 * ((idx.astype(np.int32) % 3) == 0), z_out, FX_PX, min_px=0.9, max_px=2.3
    )
    em = np.zeros(n, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    em["u0"] = u0
    em["v0"] = v0
    em["z_m"] = z_out
    em["half_w"] = hw
    em["half_h"] = hw
    em["tier"] = 3
    em["layer_id"] = 3
    em["salience"] = 255
    bright = ((idx.astype(np.int32) % 4) == 0)[:, None]
    col = np.where(
        bright,
        np.array([255, 224, 128], dtype=np.uint8),
        np.array([240, 128, 40], dtype=np.uint8),
    )
    em["rgb_hd"] = col
    em["rgb_t1"] = col
    em["rgb_t2"] = col
    em["rgb_t3"] = col
    return em


def make_street_shadow(
    foot_xyz: tuple[float, float, float], height_above_street: float, scale: float
) -> np.ndarray:
    """Grounded shadow on the NYC asphalt that shrinks & softens as the Monk levitates higher!"""
    fade = max(0.0, 1.0 - height_above_street / 6.5)
    if fade <= 0.05:
        return np.zeros(0, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    n = 48
    idx = np.arange(n, dtype=np.float32)
    r = np.sqrt((idx + 0.5) / float(n)) * (0.38 * scale * (0.5 + 0.5 * fade))
    ang = idx * 2.3999632
    wx = foot_xyz[0] + np.cos(ang) * r
    wy = foot_xyz[1] - 0.05 + np.sin(ang) * r * 0.35
    wz = foot_xyz[2] - 0.02
    u0, v0, z_m = world_to_ray_uvz_vec(wx, wy, wz)
    hw = np.clip(0.026 * scale * (FX_PX / z_m), 0.9, 2.5).astype(np.float32)
    sh = np.zeros(n, dtype=PC.VGM_ADAPTIVE_ATOM_DTYPE)
    sh["u0"] = u0
    sh["v0"] = v0
    sh["z_m"] = z_m
    sh["half_w"] = hw
    sh["half_h"] = hw * 0.55
    sh["tier"] = 2
    sh["layer_id"] = 3
    sh["salience"] = 40
    c = int(28 + (1.0 - fade) * 42)
    rgb = np.array([c, c + 2, c + 6], dtype=np.uint8)
    sh["rgb_hd"] = rgb
    sh["rgb_t1"] = rgb
    sh["rgb_t2"] = rgb
    sh["rgb_t3"] = rgb
    return sh


def sample_monk_choreography(t_sec: float) -> dict[str, Any]:
    """5-Act DBZ/Akira choreography timing, camera orbit, gravity lift, blast dome & wasteland reveal."""
    # Act 1 (0.0-2.5s): Style-flattened HD-2D compile + NYC 3D Z-space expansion
    # Act 2 (2.5-6.2s): Mid-street levitation at human scale + DBZ Ki aura + Akira street gravity lift
    # Act 3 (6.2-9.05s): Impact flash -> expanding 3D Akira white-gold dome obliterating Manhattan
    # Act 4 (9.05-11.8s): Flash decay revealing the 3D Z-space Wasteland + rolling shockwave dust ring
    # Act 5 (11.8-15.0s): Serene descent over the scorched wasteland + grand 3D parallax sweep

    z_expand = smoothstep(0.15, 2.25, t_sec)
    pix_stage = smoothstep(0.05, 0.70, t_sec)
    scan_u = (t_sec / 0.80) if t_sec < 0.80 else -1.0

    # Monk world anchor: dead-center of the NYC street (u=0.495, z=10.2m, at exact human street scale!)
    street_u, street_v, street_z = 0.495, 0.855, 10.2
    sx_0, sy_0, sz_0 = ray_uvz_to_world(street_u, street_v, street_z)

    # Smooth vertical levitation up mid-street (0m -> +3.1m above asphalt, hovering squarely mid-canyon!)
    lev_up = smoothstep(2.45, 5.60, t_sec)
    descend = smoothstep(11.80, 14.50, t_sec)
    hover_bob = 0.11 * math.sin(t_sec * 3.8) * smoothstep(2.6, 3.4, t_sec) * (1.0 - 0.5 * descend)
    height_m = (3.15 * lev_up - 1.65 * descend) + hover_bob
    height_m = max(0.0, height_m)

    # Monk 3D position (during Act 1 unfolding, track interpolated street Z so zero clipping!)
    eff_street_z = 14.0 + (street_z - 14.0) * z_expand
    mx, my, mz_base = ray_uvz_to_world(street_u, street_v, eff_street_z - 0.35)
    monk_xyz = (mx, my, mz_base + height_m)
    monk_center = (mx, my, mz_base + height_m + 0.82)

    # Ki charge-up intensity (builds through Act 2, peaks right at t=6.2s!)
    charge_w = smoothstep(2.90, 6.15, t_sec) * (1.0 - smoothstep(6.25, 6.50, t_sec))

    # Akira telekinetic gravity lift of nearby NYC street & building atoms (t=3.6..6.35s)
    grav_lift = smoothstep(3.60, 6.20, t_sec)

    # Impact frame flash (classic anime monochrome flash right at t=6.22..6.38s!)
    impact_frame = 1.0 if (6.22 <= t_sec <= 6.38) else 0.0

    # Expanding 3D spherical Akira white-gold energy dome (t=6.38..9.00s):
    # Grows cleanly from 0.4m -> 9.2m (engulfing street & tenements right in front of the camera!)
    # then triggers the radiant whiteout flash right as the shockwave wall hits the camera lens!
    blast_u = smoothstep(6.38, 8.75, t_sec)
    dome_radius = (0.45 + 11.2 * (blast_u ** 1.35)) if (6.38 <= t_sec <= 8.95) else 0.0
    dome_alpha = smoothstep(6.38, 6.52, t_sec) * (1.0 - smoothstep(8.45, 8.95, t_sec))

    # Peak Akira whiteout flash bridging NYC obliteration -> Wasteland reveal!
    if t_sec < 8.05:
        bang_flash = 0.0
    elif t_sec < 8.65:
        bang_flash = smoothstep(8.05, 8.65, t_sec)
    elif t_sec < 9.10:
        bang_flash = 1.0
    else:
        bang_flash = 1.0 - smoothstep(9.10, 10.65, t_sec)

    # Scene swap happens cleanly at peak whiteout (t = 8.90s, bang_flash == 1.0!)
    is_wasteland = t_sec >= 8.90

    # Rolling wasteland shockwave dust ring (t=9.1..12.2s)
    if t_sec >= 9.05 and t_sec <= 12.6:
        du = (t_sec - 9.05) / 3.55
        dust_ring_r = 2.0 + 26.0 * (du ** 0.85)
        dust_ring_alpha = (1.0 - smoothstep(0.35, 1.0, du)) * 0.95
    else:
        dust_ring_r = 0.0
        dust_ring_alpha = 0.0

    ember_w = smoothstep(9.2, 10.2, t_sec)

    # Camera choreography + subtle DBZ/Akira kinetic tremble during charge & detonation!
    shake_amp = 0.0
    if 4.2 <= t_sec < 6.38:
        shake_amp = 0.45 * smoothstep(4.2, 6.2, t_sec)
    elif 6.38 <= t_sec < 9.3:
        shake_amp = 1.15 * (1.0 - 0.5 * smoothstep(8.4, 9.3, t_sec))
    shake_yaw = shake_amp * math.sin(t_sec * 57.0)
    shake_pitch = shake_amp * 0.7 * math.cos(t_sec * 49.0)

    if t_sec < 2.5:
        u1 = t_sec / 2.5
        cam_yaw = 5.5 * math.sin(u1 * math.pi * 1.2)
        cam_pitch = 1.8 * math.sin(u1 * math.pi)
        cam_zoom_extra = 1.06 + 0.04 * u1
        act_label = "ACT 1: FLATTENED NYC + Z-SPACE"
    elif t_sec < 6.22:
        u2 = (t_sec - 2.5) / 3.72
        cam_yaw = -4.5 * math.sin(u2 * math.pi)
        cam_pitch = 1.5 - 3.0 * smoothstep(0.0, 1.0, u2)
        cam_zoom_extra = 1.10 + 0.14 * smoothstep(0.0, 1.0, u2)
        act_label = "ACT 2: MID-STREET LEVITATE + KI"
    elif t_sec < 8.95:
        u3 = (t_sec - 6.22) / 2.73
        cam_yaw = 3.5 * math.sin(u3 * math.pi)
        cam_pitch = -1.5 + 1.5 * u3
        cam_zoom_extra = 1.24 - 0.14 * smoothstep(0.0, 1.0, u3)
        act_label = "ACT 3: AKIRA/DBZ 3D FLASH DOME"
    elif t_sec < 11.8:
        u4 = (t_sec - 8.90) / 2.90
        cam_yaw = -4.8 * smoothstep(0.0, 1.0, u4)
        cam_pitch = 0.0 - 1.2 * math.sin(u4 * math.pi)
        cam_zoom_extra = 1.13
        act_label = "ACT 4: WASTELAND REVEALED"
    else:
        u5 = (t_sec - 11.8) / 3.2
        cam_yaw = -4.8 + 9.6 * smoothstep(0.0, 1.0, u5)
        cam_pitch = 0.0 + 1.8 * math.sin(u5 * math.pi)
        cam_zoom_extra = 1.12
        act_label = "ACT 5: WASTELAND Z-ORBIT"

    cam_yaw += shake_yaw
    cam_pitch += shake_pitch

    # Exact 3D relief-aware inscribed orbit zoom across true scene relief [z_near=6.8m..z_far=28.5m] (v1.4.0!)
    eff_z_far = 26.5 if is_wasteland else 28.5
    inscribed = PC.inscribed_orbit_zoom_3d(
        cam_yaw, cam_pitch, FOV_H_DEG, 1.0, z_near_m=6.8, z_far_m=eff_z_far, ref_cam_y=REF_CAM_Y, safety=1.05
    )
    cam_zoom = inscribed * (1.0 + 0.05 * smoothstep(2.5, 6.2, t_sec) * (1.0 - smoothstep(6.2, 8.9, t_sec)))

    return {
        "z_expand": z_expand,
        "pix_stage": pix_stage,
        "scan_u": scan_u,
        "monk_xyz": monk_xyz,
        "monk_center": monk_center,
        "street_foot_xyz": (mx, my, mz_base),
        "height_m": height_m,
        "charge_w": charge_w,
        "grav_lift": grav_lift,
        "impact_frame": impact_frame,
        "dome_radius": dome_radius,
        "dome_alpha": dome_alpha,
        "bang_flash": bang_flash,
        "is_wasteland": is_wasteland,
        "dust_ring_r": dust_ring_r,
        "dust_ring_alpha": dust_ring_alpha,
        "ember_w": ember_w,
        "cam_yaw": cam_yaw,
        "cam_pitch": cam_pitch,
        "cam_zoom": cam_zoom,
        "act_label": act_label,
        "monk_yaw": 0.18 * math.sin(t_sec * 1.7) * (1.0 - charge_w) + 0.08 * math.sin(t_sec * 9.0) * charge_w,
    }


def save_zspace_diagnostic_plate(
    nyc_flat_hd2d: np.ndarray,
    nyc_z: np.ndarray,
    waste_flat_hd2d: np.ndarray,
    nyc_atoms: np.ndarray,
    monk_atoms_demo: np.ndarray,
    out_path: Path,
) -> None:
    """4-panel proof plate showing flattened NYC, NYC 3D Z-space, flattened Wasteland & +20 deg Oblique Canyon!"""
    tw, th = 512, 512
    pa = np.asarray(Image.fromarray(nyc_flat_hd2d).resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
    pa = PC.draw_bitmap_hud_bar(pa, "A: FLATTENED NYC (0 SAT BLOWUP)")

    zn = np.clip((nyc_z - 5.0) / (58.0 - 5.0), 0.0, 1.0)
    r_z = np.clip(1.5 - np.abs(4.0 * zn - 3.0), 0.0, 1.0)
    g_z = np.clip(1.5 - np.abs(4.0 * zn - 2.0), 0.0, 1.0)
    b_z = np.clip(1.5 - np.abs(4.0 * zn - 1.0), 0.0, 1.0)
    z_rgb = (np.stack([r_z, g_z, b_z], axis=-1) * 255.0).astype(np.uint8)
    pb = np.asarray(Image.fromarray(z_rgb).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
    pb = PC.draw_bitmap_hud_bar(pb, "B: NYC Z-SPACE (5.0M..62.0M)")

    pc = np.asarray(Image.fromarray(waste_flat_hd2d).resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
    pc = PC.draw_bitmap_hud_bar(pc, "C: FLATTENED WASTELAND (HD-2D)")

    combo = np.concatenate([nyc_atoms, monk_atoms_demo])
    oblique = PC.render_atom_field_rgb24(
        combo,
        width=W,
        height=H,
        fov_h_deg=FOV_H_DEG,
        ref_cam_y=REF_CAM_Y,
        yaw_deg=18.0,
        pitch_deg=6.0,
        zoom=1.08,
        pix_stage=1.0,
        bg_rgb=(18, 22, 30),
        hud_text="D: +18 DEG 3D CANYON OBLIQUE",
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

    # 1. Load & style-flatten NYC photo (1024x1024) + Wasteland seed (cleanly trimmed of stock border!)
    nyc_src = np.asarray(Image.open(NYC_IMAGE_PATH).convert("RGB"), dtype=np.uint8)
    nyc_hd = np.asarray(Image.fromarray(nyc_src).resize((W, H), Image.Resampling.LANCZOS), dtype=np.uint8)

    waste_raw = np.asarray(Image.open(WASTELAND_IMAGE_PATH).convert("RGB"), dtype=np.uint8)
    # Trim bottom-left Adobe Stock ID bar cleanly before flattening
    wh, ww = waste_raw.shape[:2]
    waste_crop = waste_raw[0 : int(wh * 0.968), int(ww * 0.036) : ww]
    waste_hd = np.asarray(Image.fromarray(waste_crop).resize((W, H), Image.Resampling.LANCZOS), dtype=np.uint8)

    monk_src = np.asarray(Image.open(MONK_IMAGE_PATH).convert("RGB"), dtype=np.uint8)

    # Edge-preserving pixel flattening + fast vectorized photo-safe BGR555 ladder (NO foliage/brick saturation!)
    nyc_q = flatten_and_quantize_rw(
        nyc_hd, radius=5, eps=0.018, passes=2, sat_scale=0.86, sat_cap=0.66, luma_levels=12, n_colors=56, dither_strength=0.08
    )
    waste_q = flatten_and_quantize_rw(
        waste_hd, radius=6, eps=0.022, passes=2, sat_scale=0.88, sat_cap=0.64, luma_levels=11, n_colors=48, dither_strength=0.10
    )

    t0 = time.perf_counter()
    nyc_z = build_nyc_zspace(nyc_hd)
    waste_z = build_wasteland_zspace(waste_hd)
    t_zspace = (time.perf_counter() - t0) * 1000.0

    # Emit structure-adaptive 3D atom slabs with v1.4.0 multi-strata depth-cliff backdrop & lip overlap!
    t0 = time.perf_counter()
    nyc_emit = PC.emit_structure_adaptive_atoms(
        nyc_q["flat_rgb"],
        world_z=nyc_z,
        salience_u8=nyc_q["sal_u8"],
        rgb_src=nyc_q["flat_rgb"],
        rgb_t1=nyc_q["rgb_hd2d"],
        rgb_t2=nyc_q["rgb_t2"],
        rgb_t3=nyc_q["rgb_t3"],
        t1_sal_thresh=42,
        t2_sal_thresh=94,
        t3_sal_thresh=165,
        bg_subpx_thresh=238,
        emit_inpaint_bg=False,
        emit_cliff_backdrop=True,
        depth_cliff_thresh_m=3.5,
        depth_cliff_lip_scale=0.34,
    )
    nyc_atoms_base = nyc_emit["atoms"]
    nyc_atoms_base["layer_id"] = 0

    waste_emit = PC.emit_structure_adaptive_atoms(
        waste_q["flat_rgb"],
        world_z=waste_z,
        salience_u8=waste_q["sal_u8"],
        rgb_src=waste_q["flat_rgb"],
        rgb_t1=waste_q["rgb_hd2d"],
        rgb_t2=waste_q["rgb_t2"],
        rgb_t3=waste_q["rgb_t3"],
        t1_sal_thresh=42,
        t2_sal_thresh=94,
        t3_sal_thresh=165,
        bg_subpx_thresh=238,
        emit_inpaint_bg=False,
        emit_cliff_backdrop=True,
        depth_cliff_thresh_m=4.5,
        depth_cliff_lip_scale=0.25,
    )
    waste_atoms_base = waste_emit["atoms"]
    waste_atoms_base["layer_id"] = 0
    t_emit = (time.perf_counter() - t0) * 1000.0

    # Precompute NYC 3D world coords + radial blast vectors around the mid-street epicenter!
    nyc_wx, nyc_wy, nyc_wz = atoms_to_world_xyz(nyc_atoms_base)
    nyc_z_target = nyc_atoms_base["z_m"].copy()
    nyc_z_flat = np.full_like(nyc_z_target, 14.0)
    nyc_hw_base = nyc_atoms_base["half_w"].copy()
    nyc_hh_base = nyc_atoms_base["half_h"].copy()
    nyc_rgb_t1_base = nyc_atoms_base["rgb_t1"].copy()

    # Deterministic per-atom blast turbulence seeds for dramatic Akira radial shear!
    n_nyc = len(nyc_atoms_base)
    h_seed = ((np.arange(n_nyc, dtype=np.uint32) * 2654435761) & 0xFFFF).astype(np.float32) / 65535.0
    h_seed2 = (((np.arange(n_nyc, dtype=np.uint32) * 2246822519) >> 8) & 0xFFFF).astype(np.float32) / 65535.0

    # Compile Monk into our airtight 3-layer volumetric 3D rig!
    t0 = time.perf_counter()
    monk_rig = build_monk_rig(monk_src)
    t_monk = (time.perf_counter() - t0) * 1000.0

    print(
        f"[COMPILE] NYC: flatten={nyc_q['t_flat_ms']:.1f} ms, BGR555_quant={nyc_q['t_quant_ms']:.1f} ms, "
        f"atoms={nyc_emit['counts']['total_atoms']:,} | "
        f"Wasteland: flatten={waste_q['t_flat_ms']:.1f} ms, BGR555_quant={waste_q['t_quant_ms']:.1f} ms, "
        f"atoms={waste_emit['counts']['total_atoms']:,} | C++20 emit={t_emit:.1f} ms"
    )
    print(
        f"[COMPILE] Monk 3D volumetric rig: {monk_rig['n_atoms']:,} atoms "
        f"({monk_rig['n_fg_px']:,} fg px, grid={monk_rig['grid_shape'][1]}x{monk_rig['grid_shape'][0]}) "
        f"in {t_monk:.1f} ms | Z-space={t_zspace:.1f} ms"
    )

    # 2. Render 450 frames (1024x1024 @ 30fps) via C++20 libvgm2_native.so -> ffmpeg H.264!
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

    nyc_work = nyc_atoms_base.copy()
    frame_buf = np.empty((H, W, 3), dtype=np.uint8)
    sheet_targets = [24, 152, 190, 210, 345, 425]
    sheet_frames: dict[int, np.ndarray] = {}
    audit_frames: dict[str, np.ndarray] = {}
    monk_demo_for_plate: np.ndarray | None = None

    render_times_ms: list[float] = []
    t_render_start = time.perf_counter()

    # Reference blast epicenter (mid-street where Monk levitates!)
    epi_x, epi_y, epi_z = ray_uvz_to_world(0.495, 0.855, 10.2 - 0.35)
    epi_z += 3.15 + 0.82
    dx_e = nyc_wx - np.float32(epi_x)
    dy_e = nyc_wy - np.float32(epi_y)
    dz_e = nyc_wz - np.float32(epi_z)
    dist_3d = np.sqrt(dx_e * dx_e + dy_e * dy_e + dz_e * dz_e + np.float32(0.05)).astype(np.float32)
    inv_dist = (np.float32(1.0) / dist_3d).astype(np.float32)
    ux_e = dx_e * inv_dist
    uy_e = dy_e * inv_dist
    uz_e = dz_e * inv_dist

    for fi in range(N_FRAMES):
        t_sec = fi / float(FPS)
        st = sample_monk_choreography(t_sec)

        # Articulated 3D Monk (heroic mid-street scale: ~1.28x so face/eyes/halo stay razor legible!)
        monk_atoms = articulate_monk_frame(
            monk_rig,
            world_pos=st["monk_xyz"],
            scale=1.28,
            yaw_rad=st["monk_yaw"],
            t_sec=t_sec,
            charge_w=st["charge_w"],
            flash_glow=st["bang_flash"],
        )
        if fi == 152:
            monk_demo_for_plate = monk_atoms.copy()

        # Volumetric Ki aura + expanding 3D Akira Dome + rolling wasteland shockwave dust ring
        fx_atoms = make_ki_aura_and_dome_atoms(
            st["monk_center"],
            t_sec=t_sec,
            charge_w=st["charge_w"],
            dome_radius=st["dome_radius"],
            dome_alpha=st["dome_alpha"],
            dust_ring_r=st["dust_ring_r"],
            dust_ring_alpha=st["dust_ring_alpha"],
            ground_z_w=st["street_foot_xyz"][2],
        )

        if not st["is_wasteland"]:
            # NYC World (Acts 1-3): Z-space expansion -> Akira gravity lift -> 3D spherical blast wave!
            z_exp = st["z_expand"]
            if st["dome_radius"] > 0.2:
                # Vectorized 3D spherical Akira shockwave obliteration in exact Z-order!
                R = np.float32(st["dome_radius"])
                # Mask: keep atoms outside the vaporized inner core (R - 1.2m)
                keep = dist_3d > (R - np.float32(1.2))
                # Shockwave rim: atoms within [R - 1.2m, R + 3.2m] incandesce & blast outward!
                rim_s = np.clip((R + np.float32(3.2) - dist_3d) / np.float32(4.4), 0.0, 1.0)
                blast_push = (rim_s * rim_s) * (np.float32(4.5) + h_seed * np.float32(5.5))
                wx_cur = nyc_wx[keep] + ux_e[keep] * blast_push[keep]
                wy_cur = nyc_wy[keep] + uy_e[keep] * blast_push[keep]
                wz_cur = nyc_wz[keep] + (uz_e[keep] + np.float32(0.35)) * blast_push[keep]

                u0_b, v0_b, z_b = world_to_ray_uvz_vec(wx_cur, wy_cur, wz_cur)
                world_slice = nyc_atoms_base[keep].copy()
                world_slice["u0"] = u0_b
                world_slice["v0"] = v0_b
                world_slice["z_m"] = z_b
                # Incandescent Akira white-gold flare right on the disintegrating shockwave front!
                r_k = rim_s[keep][:, None]
                if len(r_k) > 0 and float(r_k.max()) > 0.01:
                    col = world_slice["rgb_t1"].astype(np.float32)
                    col = col * (1.0 - r_k * 0.92) + np.array([255.0, 238.0, 175.0], dtype=np.float32) * (r_k * 0.92)
                    world_slice["rgb_t1"] = np.clip(col, 0, 255).astype(np.uint8)
            else:
                if z_exp < 0.9999:
                    nyc_work["z_m"] = nyc_z_flat + (nyc_z_target - nyc_z_flat) * z_exp
                    nyc_work["u0"] = nyc_atoms_base["u0"]
                    nyc_work["v0"] = nyc_atoms_base["v0"]
                    nyc_work["rgb_t1"] = nyc_rgb_t1_base
                elif st["grav_lift"] > 0.005:
                    # Subtle psychic canyon tremor (keeps NYC brick facades 100% solid & crack-free while
                    # dedicated 3D street rubble chunks levitate cleanly around the Monk!)
                    g_t = np.float32(st["grav_lift"])
                    near_w = np.clip((np.float32(14.0) - dist_3d) / np.float32(11.0), 0.0, 1.0)
                    tremor = near_w * g_t * np.float32(0.035) * np.sin(np.float32(t_sec * 36.0) + h_seed * np.float32(12.0))
                    u0_g, v0_g, z_g = world_to_ray_uvz_vec(nyc_wx, nyc_wy, nyc_wz + tremor)
                    nyc_work["u0"] = u0_g
                    nyc_work["v0"] = v0_g
                    nyc_work["z_m"] = z_g
                    nyc_work["rgb_t1"] = nyc_rgb_t1_base
                else:
                    nyc_work["z_m"] = nyc_z_target
                    nyc_work["u0"] = nyc_atoms_base["u0"]
                    nyc_work["v0"] = nyc_atoms_base["v0"]
                    nyc_work["rgb_t1"] = nyc_rgb_t1_base
                world_slice = nyc_work

            shadow_atoms = make_street_shadow(st["street_foot_xyz"], st["height_m"], 1.0)
            all_atoms = np.concatenate([world_slice, shadow_atoms, monk_atoms, fx_atoms])
            bg_col = (242, 238, 224)
        else:
            # Post-Blast 3D Z-Space Wasteland (Acts 4-5!)
            embers = make_wasteland_embers(t_sec, st["ember_w"])
            shadow_atoms = make_street_shadow(st["street_foot_xyz"], st["height_m"], 1.0)
            all_atoms = np.concatenate([waste_atoms_base, shadow_atoms, monk_atoms, fx_atoms, embers])
            bg_col = (196, 178, 134)

        hud = (
            f"{st['act_label']} | H={st['height_m']:.1f}M | "
            f"{len(all_atoms)//1000}K ATOMS | HD-2D"
        )
        # Analytic 3D Z-buffered Akira flash dome center in reference-camera (u, v, z)
        mc_u, mc_v, mc_z = world_to_ray_uvz_vec(
            np.array([st["monk_center"][0]], dtype=np.float32),
            np.array([st["monk_center"][1]], dtype=np.float32),
            np.array([st["monk_center"][2]], dtype=np.float32),
        )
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
            sing_uvz=(float(mc_u[0]) / float(W), float(mc_v[0]) / float(H), float(mc_z[0])),
            bang_flash=st["bang_flash"],
            pix_stage=st["pix_stage"],
            scan_u=st["scan_u"],
            max_splat_half_px=12.0,
            near_cull_z=0.70,
            flash_dome_radius_m=st["dome_radius"],
            flash_engulf_t=st["dome_alpha"],
            bg_rgb=bg_col,
            hud_text=hud,
            out_buf=frame_buf,
        )
        render_times_ms.append((time.perf_counter() - tr0) * 1000.0)
        # Brief 5-frame classic Akira / DBZ high-contrast impact frame right at detonation trigger!
        if st["impact_frame"] > 0.5:
            lum_f = (
                0.299 * frame_buf[..., 0].astype(np.float32)
                + 0.587 * frame_buf[..., 1].astype(np.float32)
                + 0.114 * frame_buf[..., 2].astype(np.float32)
            )
            hi = lum_f > 118.0
            # Crisp stark black-and-white/gold anime impact frame (keep HUD bar intact!)
            imp = np.where(
                hi[..., None],
                np.array([255, 250, 224], dtype=np.uint8),
                np.array([12, 10, 16], dtype=np.uint8),
            )
            frame_buf[: H - 30] = imp[: H - 30]

        assert ff.stdin is not None
        ff.stdin.write(frame_buf.tobytes())

        if fi in sheet_targets:
            sheet_frames[fi] = frame_buf.copy()
        if fi in (75, 110, 111, 345, 425):
            audit_frames[f"f{fi}"] = frame_buf.copy()

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()
    t_render_total = time.perf_counter() - t_render_start

    # 3. Save 3x2 HD Contact Sheet spanning all 5 Acts!
    tw, th = 512, 512
    sheet = np.zeros((th * 2, tw * 3, 3), dtype=np.uint8)
    for idx_s, f_idx in enumerate(sheet_targets):
        r, c = idx_s // 3, idx_s % 3
        thumb = np.asarray(
            Image.fromarray(sheet_frames[f_idx]).resize((tw, th), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = thumb
    Image.fromarray(sheet).save(OUT_SHEET)

    # 4. Save 4-panel Z-Space & Style-Flattening Proof Plate!
    assert monk_demo_for_plate is not None
    save_zspace_diagnostic_plate(
        nyc_q["rgb_hd2d"], nyc_z, waste_q["rgb_hd2d"], nyc_atoms_base, monk_demo_for_plate, OUT_ZPLATE
    )

    # 5. Run first-class v1.4.0 Q1-Q5 Granularity & Visual Quality Audit on BOTH NYC & Wasteland!
    # Use an out-of-gamut dark sentinel bg_rgb=(6, 11, 19) for exact interior-hole & border-void detection
    # (so genuine bright NYC sky pixels are never miscounted as unrendered clear-color voids!).
    audit_bg = (6, 11, 19)
    nyc_0deg = PC.render_atom_field_rgb24(
        nyc_atoms_base, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=0.0, pitch_deg=0.0, zoom=1.0, pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=audit_bg,
    )
    nyc_oblique_p = PC.render_atom_field_rgb24(
        nyc_atoms_base, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=5.0, pitch_deg=1.5,
        zoom=PC.inscribed_orbit_zoom_3d(5.0, 1.5, FOV_H_DEG, 1.0, 6.8, 28.5, ref_cam_y=REF_CAM_Y, safety=1.05),
        pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=audit_bg,
    )
    nyc_oblique_n = PC.render_atom_field_rgb24(
        nyc_atoms_base, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=-5.0, pitch_deg=-1.5,
        zoom=PC.inscribed_orbit_zoom_3d(-5.0, -1.5, FOV_H_DEG, 1.0, 6.8, 28.5, ref_cam_y=REF_CAM_Y, safety=1.05),
        pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=audit_bg,
    )
    nyc_q_audit = PC.evaluate_compilation_granularity_and_quality(
        nyc_q["rgb_hd2d"],
        nyc_0deg,
        nyc_atoms_base,
        oblique_frames=[nyc_oblique_p, nyc_oblique_n],
        orbit_pair=(audit_frames["f110"], audit_frames["f111"]),
        bg_rgb=audit_bg,
        hud_bar_px=34,
        check_bgr555_grid=nyc_q["rgb_hd2d"],
    )
    waste_0deg = PC.render_atom_field_rgb24(
        waste_atoms_base, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=0.0, pitch_deg=0.0, zoom=1.0, pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=audit_bg,
    )
    waste_ob_p = PC.render_atom_field_rgb24(
        waste_atoms_base, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=4.8, pitch_deg=1.5,
        zoom=PC.inscribed_orbit_zoom_3d(4.8, 1.5, FOV_H_DEG, 1.0, 7.0, 26.5, ref_cam_y=REF_CAM_Y, safety=1.05),
        pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=audit_bg,
    )
    waste_ob_n = PC.render_atom_field_rgb24(
        waste_atoms_base, width=W, height=H, fov_h_deg=FOV_H_DEG, ref_cam_y=REF_CAM_Y,
        yaw_deg=-4.8, pitch_deg=-1.2,
        zoom=PC.inscribed_orbit_zoom_3d(-4.8, -1.2, FOV_H_DEG, 1.0, 7.0, 26.5, ref_cam_y=REF_CAM_Y, safety=1.05),
        pix_stage=1.0, max_splat_half_px=12.0, bg_rgb=audit_bg,
    )
    waste_q_audit = PC.evaluate_compilation_granularity_and_quality(
        waste_q["rgb_hd2d"],
        waste_0deg,
        waste_atoms_base,
        oblique_frames=[waste_ob_p, waste_ob_n],
        bg_rgb=audit_bg,
        hud_bar_px=34,
        check_bgr555_grid=waste_q["rgb_hd2d"],
    )

    total_wall = time.perf_counter() - t_start
    mean_ms = float(np.mean(render_times_ms))
    p99_ms = float(np.percentile(render_times_ms, 99.0))
    c_fps = 1000.0 / max(1e-6, mean_ms)
    e2e_fps = N_FRAMES / max(1e-6, t_render_total)

    report = {
        "benchmark": "monk_nyc_akira_wasteland_2p5d_hd2d_zspace_proof",
        "engine_version": "v1.4.0 (C++20 Guided-Filter + C++20 BGR555 Contraction/LUT + Analytic Z-Buffered Akira Dome + Depth-Cliff Backdrop + 3D Inscribed Orbit Zoom)",
        "quantizer_speedup_vs_v1_3_0": {
            "previous_canyon_ladder_ms": 8153.4,
            "new_nyc_ladder_ms": round(nyc_q["t_quant_ms"], 2),
            "new_wasteland_ladder_ms": round(waste_q["t_quant_ms"], 2),
            "speedup_factor": round(8153.4 / max(1.0, nyc_q["t_quant_ms"]), 1),
        },
        "quality_audit_Q1_Q5": {
            "nyc": nyc_q_audit,
            "wasteland": waste_q_audit,
        },
        "compilation_ms": {
            "nyc_guided_flatten": round(nyc_q["t_flat_ms"], 2),
            "nyc_bgr555_quant": round(nyc_q["t_quant_ms"], 2),
            "wasteland_guided_flatten": round(waste_q["t_flat_ms"], 2),
            "wasteland_bgr555_quant": round(waste_q["t_quant_ms"], 2),
            "zspace_nyc_plus_wasteland": round(t_zspace, 2),
            "cpp_atom_emit_both": round(t_emit, 2),
            "monk_3d_volumetric_rig": round(t_monk, 2),
        },
        "geometry_and_atoms": {
            "nyc_atoms": nyc_emit["counts"],
            "wasteland_atoms": waste_emit["counts"],
            "monk_3d_atoms": monk_rig["n_atoms"],
            "akira_dome_atoms": 22000,
            "nyc_z_range_m": [round(float(nyc_z.min()), 2), round(float(nyc_z.max()), 2)],
            "wasteland_z_range_m": [round(float(waste_z.min()), 2), round(float(waste_z.max()), 2)],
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
        f"End-to-end={e2e_fps:.1f} FPS | Wall={total_wall:.2f}s"
    )


if __name__ == "__main__":
    main()
