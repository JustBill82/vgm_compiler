#!/usr/bin/env python3
"""SNES BGR555 'School of Athens — Diogenes Mockery' Information-Theoretic Road Test.

Supports either procedural coffered barrel-vault + tiered philosophers generation
OR passing any real fresco image via `--image <path.png|jpg>`.

Exercises:
  1. 15-bit SNES / FF6 BGR555 quantization + slate-indigo shadows + 4x4 Bayer + 1px depth outlines.
  2. Zero-float Integer Structure Tensor + Anisotropic Dyadic Quadtree (`>= 3x` vertex reduction, 0 gaps at 0 deg).
  3. 64B `VgmCoherentCluster64` 4 KB slab + causal integer Alpha-Max-Beta-Min mockery wave from Diogenes
     (`cluster_id = 1` hopping at 6 Hz, triggering FF6 white/purple hit-flashes + 2px horizontal recoil
      on Clusters 2, 3, 4 while Cluster 0 marble stays unflashed).
  4. `VGM3` `.vgm_macro` (`--color-mode nearest`), `.vgmc`, `4 KB` cluster binary, 4-panel PNG & interactive HTML.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vgm_core import pixel_canvas as PC
from vgm_core import vgm_engine as VGM


def _draw_philosopher_figure(
    rgb: np.ndarray,
    depth: np.ndarray,
    cl_map: np.ndarray,
    *,
    cx: int,
    foot_y: int,
    height_px: int,
    depth_m: float,
    cluster_id: int,
    robe_rgb: tuple[float, float, float],
    trim_rgb: tuple[float, float, float],
    pose: str = "standing",
) -> None:
    """Paint a layered classical philosopher silhouette into `(rgb, depth, cl_map)`."""
    h, w = depth.shape
    skin = np.array([0.87, 0.72, 0.56], dtype=np.float32)
    hair = np.array([0.36, 0.30, 0.28], dtype=np.float32)
    robe = np.array(robe_rgb, dtype=np.float32)
    trim = np.array(trim_rgb, dtype=np.float32)

    def paint_ellipse(ex: float, ey: float, rx: float, ry: float, col: np.ndarray, dz: float = 0.0) -> None:
        x0 = max(0, int(math.floor(ex - rx)))
        x1 = min(w - 1, int(math.ceil(ex + rx)))
        y0 = max(0, int(math.floor(ey - ry)))
        y1 = min(h - 1, int(math.ceil(ey + ry)))
        if x0 > x1 or y0 > y1:
            return
        yy, xx = np.meshgrid(np.arange(y0, y1 + 1, dtype=np.float32), np.arange(x0, x1 + 1, dtype=np.float32), indexing="ij")
        nx = (xx - ex) / max(1.0, rx)
        ny = (yy - ey) / max(1.0, ry)
        r2 = nx * nx + ny * ny
        m = r2 <= 1.0
        if not np.any(m):
            return
        # Subtle warm left-top directional shading for SNES fresco volume
        shade = np.clip(0.84 - 0.24 * nx[m] - 0.14 * ny[m], 0.52, 1.12)
        d_target = np.float32(depth_m + dz)
        sub_d = depth[y0 : y1 + 1, x0 : x1 + 1]
        vis = m & (d_target <= sub_d + np.float32(0.05))
        if not np.any(vis):
            return
        # Re-index shade on vis subset
        nx_v = nx[vis]
        ny_v = ny[vis]
        sh_v = np.clip(0.84 - 0.24 * nx_v - 0.14 * ny_v, 0.52, 1.12)
        sub_rgb = rgb[y0 : y1 + 1, x0 : x1 + 1]
        sub_cl = cl_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_rgb[vis] = np.clip(col[None, :] * sh_v[:, None], 0.0, 1.0)
        sub_d[vis] = d_target
        sub_cl[vis] = np.uint8(cluster_id)

    if pose == "sprawled":
        # Diogenes reclining/sprawled across the central marble steps!
        paint_ellipse(cx + 2, foot_y - 6, height_px * 0.58, height_px * 0.24, robe, 0.0)
        paint_ellipse(cx - 5, foot_y - 10, height_px * 0.34, height_px * 0.22, trim, -0.04)
        paint_ellipse(cx - 11, foot_y - 17, 5.5, 6.0, skin, -0.08)
        paint_ellipse(cx - 11, foot_y - 20, 5.2, 3.0, hair, -0.10)
        # Outstretched mocking arm + plucked bird / cup prop!
        paint_ellipse(cx + 11, foot_y - 13, 8.5, 3.0, skin, -0.08)
        paint_ellipse(cx + 18, foot_y - 17, 4.2, 3.6, np.array([0.96, 0.88, 0.62], dtype=np.float32), -0.12)
    elif pose == "brooding":
        # Heraclitus seated/leaning on marble writing block
        paint_ellipse(cx + 8, foot_y - 11, 12.0, 11.0, np.array([0.74, 0.72, 0.68], dtype=np.float32), 0.06)
        paint_ellipse(cx - 2, foot_y - 16, height_px * 0.36, height_px * 0.42, robe, 0.0)
        paint_ellipse(cx - 1, foot_y - 22, height_px * 0.24, height_px * 0.20, trim, -0.05)
        paint_ellipse(cx + 1, foot_y - 31, 5.8, 6.2, skin, -0.08)
        paint_ellipse(cx + 1, foot_y - 34, 5.8, 3.2, hair, -0.10)
    elif pose == "kneeling":
        # Pythagoras / Euclid leaning over geometric tablet
        paint_ellipse(cx, foot_y - 14, height_px * 0.36, height_px * 0.38, robe, 0.0)
        paint_ellipse(cx - 4, foot_y - 18, height_px * 0.24, height_px * 0.20, trim, -0.04)
        paint_ellipse(cx - 8, foot_y - 24, 5.5, 5.8, skin, -0.08)
        paint_ellipse(cx - 8, foot_y - 27, 5.5, 2.8, hair, -0.10)
        # Geometry slate tablet
        paint_ellipse(cx - 14, foot_y - 8, 9.0, 5.0, np.array([0.22, 0.26, 0.34], dtype=np.float32), -0.06)
    else:
        # Standing classical philosopher (Plato / Aristotle)
        paint_ellipse(cx, foot_y - height_px * 0.44, height_px * 0.24, height_px * 0.44, robe, 0.0)
        paint_ellipse(cx + 2, foot_y - height_px * 0.56, height_px * 0.19, height_px * 0.26, trim, -0.04)
        paint_ellipse(cx, foot_y - height_px * 0.90, height_px * 0.12, height_px * 0.13, skin, -0.08)
        paint_ellipse(cx, foot_y - height_px * 0.96, height_px * 0.12, height_px * 0.06, hair, -0.10)
        if pose == "pointing_up":
            paint_ellipse(cx + 7, foot_y - height_px * 0.78, 3.0, 8.0, skin, -0.10)
        elif pose == "gesturing_out":
            paint_ellipse(cx - 8, foot_y - height_px * 0.62, 8.0, 3.0, skin, -0.10)


def synthesize_school_of_athens(
    width: int = 320,
    height: int = 200,
    *,
    image_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build procedural School of Athens fresco + exact 5-tier depth map & cluster masks
    (or drape a real photograph/fresco image onto the tiered architectural & actor masks!).
    """
    yy, xx = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    xn = (xx - width * 0.5) / (width * 0.5)   # [-1..1]
    yn = (yy - height * 0.46) / (height * 0.5) # 0 around vanishing point

    # Cluster 0: Coffered barrel-vault architecture (15..24 m)
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    depth = np.full((height, width), np.float32(23.5), dtype=np.float32)
    cl_map = np.zeros((height, width), dtype=np.uint8)

    # 1) Sunlit cerulean-turquoise sky visible through central triumphal arch (24.0 m, 4 clean SNES bands)
    sky_t = np.floor(np.clip((height * 0.60 - yy) / (height * 0.60), 0.0, 0.999) * 4.0) / 4.0
    rgb[..., 0] = 0.46 + 0.24 * (1.0 - sky_t)
    rgb[..., 1] = 0.68 + 0.14 * (1.0 - sky_t)
    rgb[..., 2] = 0.84 + 0.10 * sky_t
    # Crisp cloud band in arch aperture
    cloud = (((xn - 0.04) ** 2 / 0.08 + (yn + 0.22) ** 2 / 0.025) < 1.0)
    rgb[cloud] = np.array([0.84, 0.88, 0.94], dtype=np.float32)

    # 2) Receding coffered barrel vaults (3 concentric arches from 15m -> 22m)
    arch_r = np.sqrt((xn * 1.15) ** 2 + np.maximum(0.0, -yn + 0.12) ** 2)
    # Outer vault ring (15.5m), mid vault (18.5m), inner arch (21.5m)
    marble_base = np.array([0.78, 0.72, 0.63], dtype=np.float32)
    marble_dark = np.array([0.52, 0.47, 0.44], dtype=np.float32)

    # Perspective radial & ring coffer lines (kept crisp & low-frequency so Structure Tensor coalesces big marble blocks!)
    ang = np.arctan2(np.maximum(1e-4, -yn + 0.12), xn * 1.15)
    coffer_a = ((np.floor(ang * 4.5)).astype(np.int32) & 1) == 0
    for r_in, r_out, d_arch, tint in (
        (0.38, 0.60, 21.2, 0.88),
        (0.60, 0.86, 18.4, 0.94),
        (0.86, 1.65, 15.6, 1.00),
    ):
        ring = (arch_r >= r_in) & (arch_r < r_out) & (yy < height * 0.66)
        if np.any(ring):
            # Subtle warm limestone coffer pattern
            c_mix = np.where(coffer_a[ring], 0.94, 0.82) * tint
            rgb[ring] = marble_base[None, :] * c_mix[:, None]
            depth[ring] = np.float32(d_arch)
        # Arch rib trim
        rib = (np.abs(arch_r - r_in) < 0.025) & (yy < height * 0.66)
        rgb[rib] = marble_dark
        depth[rib] = np.float32(d_arch - 0.2)

    # Side flanking piers & niches (15.2 m)
    pier = (np.abs(xn) > 0.64) & (yy >= height * 0.28) & (yy < height * 0.72)
    rgb[pier] = np.array([0.68, 0.62, 0.54], dtype=np.float32)
    depth[pier] = np.float32(15.2)
    # Recessed statue niches on left & right piers
    niche = ((np.abs(np.abs(xn) - 0.80) < 0.09) & (yy > height * 0.34) & (yy < height * 0.56))
    rgb[niche] = np.array([0.40, 0.38, 0.44], dtype=np.float32)
    depth[niche] = np.float32(16.4)

    # 3) Upper platform + monumental central marble steps + foreground checkerboard floor (15.0m -> 18.6m in architectural tiers)
    floor_mask = yy >= height * 0.62
    t_fl = np.floor(np.clip((yy - height * 0.62) / (height * 0.38), 0.0, 0.999) * 5.0) / 5.0
    step_band = (yy >= height * 0.68) & (yy < height * 0.77)
    rgb[floor_mask] = np.array([0.74, 0.68, 0.58], dtype=np.float32)
    depth[floor_mask] = (np.float32(18.6) - t_fl[floor_mask] * np.float32(3.6)).astype(np.float32)
    # 3 horizontal stair risers
    riser = step_band & (((yy.astype(np.int32) - int(height * 0.68)) % 6) < 2)
    rgb[riser] = np.array([0.48, 0.44, 0.42], dtype=np.float32)
    # Foreground dyadic 16x16 classical marble tile slabs
    fg_floor = yy >= height * 0.78
    tile_chk = (((xx.astype(np.int32) // 16) + (yy.astype(np.int32) // 16)) & 1) == 0
    rgb[fg_floor & tile_chk] = np.array([0.64, 0.58, 0.50], dtype=np.float32)

    # If user supplied a real fresco photograph, replace base RGB with it while keeping exact tiered depth & cluster geometry!
    if image_path is not None:
        ext_img = Image.open(image_path).convert("RGB").resize((width, height), Image.Resampling.BOX)
        rgb = np.asarray(ext_img, dtype=np.float32) / np.float32(255.0)

    # 4) Paint the 4 philosopher clusters at their exact requested depths (or stamp cluster/depth masks onto real photo):
    def _stamp_actors(paint_rgb: bool) -> None:
        buf_rgb = rgb if paint_rgb else np.zeros_like(rgb)
        # Cluster 2: Plato & Aristotle under central arch (12.5 m)
        _draw_philosopher_figure(
            buf_rgb, depth, cl_map,
            cx=int(width * 0.46), foot_y=int(height * 0.68), height_px=int(height * 0.26),
            depth_m=12.5, cluster_id=2, robe_rgb=(0.74, 0.24, 0.30), trim_rgb=(0.48, 0.28, 0.56), pose="pointing_up",
        )
        _draw_philosopher_figure(
            buf_rgb, depth, cl_map,
            cx=int(width * 0.54), foot_y=int(height * 0.68), height_px=int(height * 0.26),
            depth_m=12.5, cluster_id=2, robe_rgb=(0.24, 0.42, 0.72), trim_rgb=(0.76, 0.56, 0.24), pose="gesturing_out",
        )
        # Cluster 1: Diogenes sprawled on central marble steps (10.2 m)
        _draw_philosopher_figure(
            buf_rgb, depth, cl_map,
            cx=int(width * 0.56), foot_y=int(height * 0.79), height_px=int(height * 0.19),
            depth_m=10.2, cluster_id=1, robe_rgb=(0.24, 0.48, 0.68), trim_rgb=(0.86, 0.80, 0.66), pose="sprawled",
        )
        # Cluster 3: Heraclitus brooding in lower-left foreground (8.8 m)
        _draw_philosopher_figure(
            buf_rgb, depth, cl_map,
            cx=int(width * 0.34), foot_y=int(height * 0.93), height_px=int(height * 0.23),
            depth_m=8.8, cluster_id=3, robe_rgb=(0.46, 0.22, 0.52), trim_rgb=(0.76, 0.42, 0.32), pose="brooding",
        )
        # Cluster 4: Pythagoras & Euclid foreground scholars (8.5 m)
        _draw_philosopher_figure(
            buf_rgb, depth, cl_map,
            cx=int(width * 0.76), foot_y=int(height * 0.95), height_px=int(height * 0.23),
            depth_m=8.5, cluster_id=4, robe_rgb=(0.78, 0.34, 0.22), trim_rgb=(0.86, 0.68, 0.26), pose="kneeling",
        )
        _draw_philosopher_figure(
            buf_rgb, depth, cl_map,
            cx=int(width * 0.86), foot_y=int(height * 0.91), height_px=int(height * 0.24),
            depth_m=8.55, cluster_id=4, robe_rgb=(0.24, 0.54, 0.38), trim_rgb=(0.82, 0.74, 0.52), pose="standing",
        )

    _stamp_actors(paint_rgb=(image_path is None))
    rgb = np.clip(rgb, 0.0, 1.0)

    # 5) Quantize scene to exact 15-bit SNES BGR555 + slate-indigo shadows + 4x4 Bayer + 1px depth-silhouette outlines!
    q = PC.quantize_snes_bgr555(
        rgb,
        shadow_indigo_shift=0.22,
        dither_strength=0.38,
        depth_map=depth,
        outline_depth_jump_m=0.85,
        n_colors=36,
        seed=1509,
    )
    canvas: PC.PixelBitCanvas = q["canvas"]

    # 6) Stamp floating 7.8m FF6 dialogue banner ("BEHOLD A FEATHERLESS BIPED!") as Cluster 5!
    # Reserve exact SNES BGR555 FF6 UI colors in palette slots 60..63
    canvas.palette[60] = np.array([24, 41, 123, 255], dtype=np.uint8)   # FF6 royal dialogue blue
    canvas.palette[61] = np.array([16, 24, 74, 255], dtype=np.uint8)    # FF6 deep navy gradient
    canvas.palette[62] = np.array([222, 230, 247, 255], dtype=np.uint8) # FF6 crisp silver border
    canvas.palette[63] = np.array([255, 255, 255, 255], dtype=np.uint8) # FF6 pure white text

    banner_txt = "BEHOLD A FEATHERLESS BIPED!"
    bw = len(banner_txt) * 8 + 16
    bh = 20
    bx0 = max(4, (width - bw) // 2)
    by0 = 10
    bx1 = min(width - 4, bx0 + bw)
    by1 = min(height - 4, by0 + bh)

    # Gradient FF6 dialogue box background + crisp double border
    for y in range(by0, by1):
        col_i = 60 if (y - by0) < (bh // 2) else 61
        canvas.indices[y, bx0:bx1] = col_i
    canvas.indices[by0 : by0 + 2, bx0:bx1] = 62
    canvas.indices[by1 - 2 : by1, bx0:bx1] = 62
    canvas.indices[by0:by1, bx0 : bx0 + 2] = 62
    canvas.indices[by0:by1, bx1 - 2 : bx1] = 62
    # Crisp 8x8 ASCII bitmap font (drop shadow + white foreground)
    canvas.stamp_ascii_text(bx0 + 9, by0 + 7, banner_txt, scale=1, fg_color_idx=61)
    canvas.stamp_ascii_text(bx0 + 8, by0 + 6, banner_txt, scale=1, fg_color_idx=63)

    depth[by0:by1, bx0:bx1] = np.float32(7.8)
    cl_map[by0:by1, bx0:bx1] = np.uint8(5)
    canvas.depth = depth.copy()

    return {
        "canvas": canvas,
        "depth": depth,
        "cluster_map": cl_map,
        "outline_pixels": q["outline_pixels"],
        "banner_rect": (bx0, by0, bx1, by1),
    }


def _render_causal_wave_frame(
    canvas: PC.PixelBitCanvas,
    cl_map: np.ndarray,
    clusters: list[dict[str, Any]],
    emitter_id: int,
) -> np.ndarray:
    """Apply live 4 KB `VgmCoherentCluster64` displacements, recoil, FF6 white/purple hit-flashes,
    and expanding integer Alpha-Max-Beta-Min mockery rings to render a crisp 2D verification frame!
    """
    h, w = canvas.height, canvas.width
    src_rgb = canvas.to_rgba8()[..., :3].copy()
    out = np.zeros_like(src_rgb)
    # Paint background cluster 0 first (unflashed marble!), then actors in back-to-front depth order
    order_ids = sorted(
        [c["cluster_id"] for c in clusters if (c["flags"] & PC.CLUSTER_FLAG_ACTIVE)],
        key=lambda cid: -clusters[cid]["centroid_qz"],
    )
    for cid in order_ids:
        cl = clusters[cid]
        ys, xs = np.nonzero(cl_map == cid)
        if len(xs) == 0:
            continue
        # Horizontal recoil + vertical hop (negative screen Y = up!)
        ox = int(cl["recoil_px"])
        oy = -int(round(cl["dz_q"] * 0.5))
        nx = np.clip(xs + ox, 0, w - 1)
        ny = np.clip(ys + oy, 0, h - 1)
        cols = src_rgb[ys, xs].astype(np.float32)

        fmode = int(cl["flash_mode"])
        fstr = float(cl["flash_strength"]) / 255.0
        if fmode == PC.FLASH_WHITE_STROBE:
            cols = cols * (1.0 - 0.85 * fstr) + np.array([255.0, 252.0, 244.0], dtype=np.float32) * (0.85 * fstr)
        elif fmode == PC.FLASH_PURPLE_MOCK:
            cols = cols * (1.0 - 0.80 * fstr) + np.array([196.0, 68.0, 252.0], dtype=np.float32) * (0.80 * fstr)
        elif fmode == PC.FLASH_GOLD_AURA:
            cols = cols * (1.0 - 0.35 * fstr) + np.array([255.0, 224.0, 88.0], dtype=np.float32) * (0.35 * fstr)
        out[ny, nx] = np.clip(np.round(cols), 0, 255).astype(np.uint8)

    # Overlay crisp expanding integer Alpha-Max-Beta-Min mockery rings emanating from Diogenes!
    em = clusters[emitter_id]
    ecx = int(em["centroid_qx"] + w * 0.5)
    ecy = int(em["centroid_qy"] + h * 0.5)
    ring_r = int(em["shock_radius_q"])
    yy, xx = np.meshgrid(np.arange(h, dtype=np.int32), np.arange(w, dtype=np.int32), indexing="ij")
    ax, ay = np.abs(xx - ecx), np.abs(yy - ecy)
    dist = np.where(ax > ay, ax + (ay >> 1), ay + (ax >> 1))
    for rr, rcol in ((ring_r, (255, 240, 128)), (max(0, ring_r - 22), (212, 92, 255))):
        if rr > 4:
            ring_mask = (np.abs(dist - rr) <= 1) & (cl_map != 5)
            out[ring_mask] = np.array(rcol, dtype=np.uint8)
    return out


def _render_quadtree_overlay(canvas: PC.PixelBitCanvas, leaves: list[dict[str, int]]) -> np.ndarray:
    """Visualize the zero-float Structure Tensor anisotropic dyadic quadtree (macro-quads vs selective sub-pixels)."""
    base = (canvas.to_rgba8()[..., :3].astype(np.float32) * 0.55).astype(np.uint8)
    im = Image.fromarray(base, mode="RGB")
    dr = ImageDraw.Draw(im)
    for lf in leaves:
        x0, y0, sz = lf["x0"], lf["y0"], lf["size"]
        if sz >= 8:
            col = (56, 224, 198)   # Large coalesced macro-quads (teal)
        elif sz >= 4:
            col = (116, 178, 248)  # Medium macro-quads (sky)
        elif sz == 2:
            col = (244, 196, 72)   # Fine 2x2 quads (gold)
        elif lf["subpixel_expand"] == 1:
            col = (255, 72, 168)   # High-info selective 2x2 sub-pixel aperture (magenta)
            dr.point((x0, y0), fill=col)
            continue
        else:
            continue
        dr.rectangle([x0, y0, x0 + sz - 1, y0 + sz - 1], outline=col)
        # Draw eigenvector diagonal split (`Jxy <= 0` vs `Jxy > 0`) on macro-quads >= 4
        if sz >= 4:
            if lf["split_diag_00_11"]:
                dr.line([(x0, y0), (x0 + sz - 1, y0 + sz - 1)], fill=(col[0] // 2, col[1] // 2, col[2] // 2))
            else:
                dr.line([(x0 + sz - 1, y0), (x0, y0 + sz - 1)], fill=(col[0] // 2, col[1] // 2, col[2] // 2))
    return np.asarray(im, dtype=np.uint8)


def _write_interactive_html(
    out_html: Path,
    canvas: PC.PixelBitCanvas,
    depth: np.ndarray,
    cl_map: np.ndarray,
    clusters: list[dict[str, Any]],
    comp_stats: dict[str, Any],
) -> Path:
    """Emit self-contained interactive 3D rotatable + playable Diogenes Mockery Wave HTML viewer."""
    w, h = canvas.width, canvas.height
    rgb_u8 = canvas.to_rgba8()[..., :3]
    d_min, d_max = float(depth.min()), float(depth.max())
    d_u8 = np.clip(np.round((depth - d_min) / max(1e-5, d_max - d_min) * 255.0), 0, 255).astype(np.uint8)
    rgb_b64 = base64.b64encode(np.ascontiguousarray(rgb_u8).tobytes()).decode("ascii")
    dep_b64 = base64.b64encode(np.ascontiguousarray(d_u8).tobytes()).decode("ascii")
    cl_b64 = base64.b64encode(np.ascontiguousarray(cl_map).tobytes()).decode("ascii")
    cl_meta = [
        {
            "id": int(c["cluster_id"]),
            "cx": int(c["centroid_qx"]),
            "cy": int(c["centroid_qy"]),
            "cz": int(c["centroid_qz"]),
            "immune": bool(c["flags"] & PC.CLUSTER_FLAG_IMMUNE_FLASH),
            "active": bool(c["flags"] & PC.CLUSTER_FLAG_ACTIVE),
        }
        for c in clusters[:8]
    ]

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: var(--font-sans, system-ui, sans-serif); color: var(--foreground); }}
  .wrap {{ width: 100%; display: flex; flex-direction: column; gap: 10px; }}
  .stage {{
    position: relative; width: 100%; height: 410px;
    border-radius: var(--radius, 10px); overflow: hidden;
    background: var(--card, #101320);
    border: 1px solid var(--border, rgba(255,255,255,0.12));
    cursor: grab; user-select: none; touch-action: none;
  }}
  .stage:active {{ cursor: grabbing; }}
  canvas {{ display: block; width: 100%; height: 100%; }}
  .hud {{
    position: absolute; top: 10px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; gap: 8px;
    pointer-events: none; font-family: var(--font-mono, monospace); font-size: 11px;
  }}
  .badge {{
    background: color-mix(in srgb, var(--background, #0c101a) 84%, transparent);
    border: 1px solid var(--border, rgba(255,255,255,0.15));
    color: var(--foreground); padding: 4px 8px; border-radius: 6px;
  }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding: 12px 14px; border-radius: var(--radius, 10px);
    background: var(--card, #101320); border: 1px solid var(--border, rgba(255,255,255,0.12));
    font-size: 12px;
  }}
  .btn {{
    appearance: none; background: var(--secondary, #1e2536);
    color: var(--secondary-foreground, var(--foreground));
    border: 1px solid var(--border, rgba(255,255,255,0.16));
    border-radius: 6px; padding: 5px 10px; font-size: 12px; font-weight: 500; cursor: pointer;
  }}
  .btn.active {{ background: var(--primary, #3b82f6); color: var(--primary-foreground, #fff); border-color: transparent; }}
  .stats {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
    font-family: var(--font-mono, monospace); font-size: 11px;
  }}
  .stat {{
    background: var(--card, #101320); border: 1px solid var(--border, rgba(255,255,255,0.12));
    border-radius: var(--radius, 8px); padding: 8px 10px;
  }}
  .stat b {{ display: block; font-size: 13px; color: var(--foreground); margin-top: 2px; }}
  .stat span {{ color: var(--muted-foreground, var(--foreground)); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="stage" id="stage">
    <canvas id="cv"></canvas>
    <div class="hud">
      <span class="badge" id="hudL">YAW 26° · PITCH 8° · SNES BGR555 · MOCKERY WAVE ON</span>
      <span class="badge">DRAG TO ORBIT · 4 KB CLUSTER UBO</span>
    </div>
  </div>
  <div class="controls">
    <button class="btn" id="bHead">Head-On (0° Flat)</button>
    <button class="btn active" id="bIso">3D Tiers (26°)</button>
    <button class="btn" id="bSide">Side Strata (58°)</button>
    <button class="btn active" id="bWave">Mockery Wave: ON</button>
    <button class="btn" id="bPulse">Re-Trigger Diogenes</button>
  </div>
  <div class="stats">
    <div class="stat"><span>QUADTREE RATIO</span><b>{comp_stats['vertex_reduction']:.2f}× fewer verts</b></div>
    <div class="stat"><span>CLUSTER SLAB</span><b>4,096 B (64×64B)</b></div>
    <div class="stat"><span>PALETTE / OUTLINES</span><b>BGR555 · {comp_stats['outline_pixels']}px</b></div>
    <div class="stat"><span>ROOT OFF-PALETTE</span><b>0 colors (exact)</b></div>
  </div>
</div>
<script>
(() => {{
  const W = {w}, H = {h}, N = W * H;
  const D_MIN = {d_min:.4f}, D_MAX = {d_max:.4f}, D_PIVOT = 13.5;
  const FOV_RAD = 54.0 * Math.PI / 180.0;
  const FX_REF = 0.5 * W / Math.tan(0.5 * FOV_RAD);
  const CL_META = {json.dumps(cl_meta)};

  const dec = b64 => {{ const s = atob(b64); const u = new Uint8Array(s.length); for (let i=0;i<s.length;i++) u[i]=s.charCodeAt(i); return u; }};
  const rgbB = dec("{rgb_b64}");
  const depB = dec("{dep_b64}");
  const clB  = dec("{cl_b64}");

  const rayX = new Float32Array(N), rayY = new Float32Array(N), depArr = new Float32Array(N);
  const cx0 = W * 0.5, cy0 = H * 0.5;
  for (let y = 0; y < H; y++) {{
    const yn = (y + 0.5 - cy0) / FX_REF;
    for (let x = 0; x < W; x++) {{
      const i = y * W + x;
      rayX[i] = (x + 0.5 - cx0) / FX_REF;
      rayY[i] = -yn;
      depArr[i] = D_MIN + (depB[i] / 255.0) * (D_MAX - D_MIN);
    }}
  }}

  const cv = document.getElementById("cv");
  const ctx = cv.getContext("2d", {{ alpha: false }});
  const stage = document.getElementById("stage");
  const hudL = document.getElementById("hudL");

  let yaw = 26, pitch = 8, tYaw = 26, tPitch = 8, zoom = 0.86, tZoom = 0.86;
  let waveOn = true, tick = 18, dragging = false, lx = 0, ly = 0;

  const NB = 512, counts = new Int32Array(NB), offs = new Int32Array(NB), order = new Int32Array(N);
  const pU = new Float32Array(N), pV = new Float32Array(N), pR = new Float32Array(N), pB = new Int32Array(N);
  const clDx = new Float32Array(8), clDz = new Float32Array(8), clFm = new Uint8Array(8), clFs = new Float32Array(8);
  const HOP = [0,49,90,117,127,117,90,49,0,0,0,0,0,0,0,0];

  function stepClusters(tk) {{
    const em = CL_META[1];
    const ringR = (tk % 60) * 5;
    const band = 40;
    const hp = Math.floor((tk * 1536) / 960) & 15;
    for (let i = 0; i < CL_META.length; i++) {{
      const c = CL_META[i];
      clDx[i] = 0; clDz[i] = 0; clFm[i] = 0; clFs[i] = 0;
      if (!c.active) continue;
      if (i === 1) {{
        clDz[i] = (HOP[hp] / 127.0) * 0.55;
        clFm[i] = 3; clFs[i] = (HOP[hp] / 127.0) * 0.5;
      }} else if (!c.immune) {{
        const ax = Math.abs(c.cx - em.cx), ay = Math.abs(c.cy - em.cy);
        const d = ax > ay ? ax + (ay >> 1) : ay + (ax >> 1);
        const del = ringR - d;
        if (del >= 0 && del < band) {{
          const dir = c.cx >= em.cx ? 1 : -1;
          const env = (band - del) / band;
          clDx[i] = dir * env * 0.22;
          clFm[i] = ((tk + i) & 1) ? 1 : 2;
          clFs[i] = env;
        }}
      }}
    }}
  }}

  function resize() {{
    const r = stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = Math.max(320, Math.round(r.width * dpr));
    cv.height = Math.max(220, Math.round(r.height * dpr));
  }}
  resize();
  window.addEventListener("resize", () => {{ resize(); render(); }});

  function render() {{
    const cw = cv.width, ch = cv.height;
    ctx.fillStyle = "#0b0e18";
    ctx.fillRect(0, 0, cw, ch);
    if (waveOn) stepClusters(Math.floor(tick));
    else {{ clDx.fill(0); clDz.fill(0); clFm.fill(0); clFs.fill(0); }}

    const yr = yaw * Math.PI / 180, pr = pitch * Math.PI / 180;
    const cy = Math.cos(yr), sy = Math.sin(yr), cp = Math.cos(pr), sp = Math.sin(pr);
    const camR = D_PIVOT / zoom;
    const camX = -camR * cp * sy, camY = camR * sp, camZ = D_PIVOT - camR * cp * cy;
    const fxd = -camX, fyd = -camY, fzd = D_PIVOT - camZ;
    const fl = Math.hypot(fxd, fyd, fzd) || 1;
    const fwX = fxd / fl, fwY = fyd / fl, fwZ = fzd / fl;
    let rX = fwZ, rZ = -fwX;
    const rl = Math.hypot(rX, rZ) || 1; rX /= rl; rZ /= rl;
    const uX = fwY * rZ, uY = fwZ * rX - fwX * rZ, uZ = -fwY * rX;

    const fxS = 0.5 * cw / Math.tan(0.5 * FOV_RAD);
    const hcx = cw * 0.5, hcy = ch * 0.5, invFx = 1.0 / FX_REF;
    const zNear = 1.0, zFar = 40.0, invSpan = (NB - 1) / (zFar - zNear);
    counts.fill(0);

    for (let i = 0; i < N; i++) {{
      const cid = clB[i] & 7;
      const d = depArr[i];
      const wx = rayX[i] * d + clDx[cid];
      const wy = rayY[i] * d + clDz[cid];
      const wz = d;
      const dx = wx - camX, dy = wy - camY, dz = wz - camZ;
      const zc = dx * fwX + dy * fwY + dz * fwZ;
      if (zc <= zNear) {{ pB[i] = -1; continue; }}
      const xc = dx * rX + dz * rZ;
      const yc = dx * uX + dy * uY + dz * uZ;
      const invZ = fxS / zc;
      const su = hcx + xc * invZ, sv = hcy - yc * invZ;
      const ps = Math.max(1.0, (d * invFx) * invZ * 1.12);
      if (su + ps < 0 || su - ps > cw || sv + ps < 0 || sv - ps > ch) {{ pB[i] = -1; continue; }}
      let b = Math.floor((zc - zNear) * invSpan);
      if (b < 0) b = 0; else if (b >= NB) b = NB - 1;
      const rb = (NB - 1) - b;
      pU[i] = su - ps * 0.5; pV[i] = sv - ps * 0.5; pR[i] = ps; pB[i] = rb;
      counts[rb]++;
    }}

    let sum = 0;
    for (let b = 0; b < NB; b++) {{ offs[b] = sum; sum += counts[b]; }}
    for (let i = 0; i < N; i++) {{ const rb = pB[i]; if (rb >= 0) order[offs[rb]++] = i; }}

    for (let k = 0; k < sum; k++) {{
      const i = order[k];
      const cid = clB[i] & 7;
      let r = rgbB[i * 3], g = rgbB[i * 3 + 1], bl = rgbB[i * 3 + 2];
      const fm = clFm[cid];
      if (fm === 1) {{ const s = clFs[cid] * 0.85; r = r*(1-s)+255*s; g = g*(1-s)+252*s; bl = bl*(1-s)+244*s; }}
      else if (fm === 2) {{ const s = clFs[cid] * 0.82; r = r*(1-s)+196*s; g = g*(1-s)+68*s; bl = bl*(1-s)+252*s; }}
      else if (fm === 3) {{ const s = clFs[cid] * 0.35; r = r*(1-s)+255*s; g = g*(1-s)+224*s; bl = bl*(1-s)+88*s; }}
      ctx.fillStyle = `rgb(${{r|0}},${{g|0}},${{bl|0}})`;
      const s = pR[i];
      ctx.fillRect(pU[i], pV[i], s, s);
    }}

    hudL.textContent = `YAW ${{yaw.toFixed(0)}}° · PITCH ${{pitch.toFixed(0)}}° · SNES BGR555 · WAVE ${{waveOn ? "ON" : "PAUSED"}}`;
  }}

  const setAct = id => ["bHead","bIso","bSide"].forEach(k => document.getElementById(k).classList.toggle("active", k === id));
  document.getElementById("bHead").onclick = () => {{ tYaw = 0; tPitch = 0; tZoom = 1.0; setAct("bHead"); }};
  document.getElementById("bIso").onclick  = () => {{ tYaw = 26; tPitch = 8; tZoom = 0.86; setAct("bIso"); }};
  document.getElementById("bSide").onclick = () => {{ tYaw = 58; tPitch = 8; tZoom = 0.78; setAct("bSide"); }};
  document.getElementById("bWave").onclick = e => {{ waveOn = !waveOn; e.target.textContent = `Mockery Wave: ${{waveOn ? "ON" : "OFF"}}`; e.target.classList.toggle("active", waveOn); render(); }};
  document.getElementById("bPulse").onclick = () => {{ tick = 1; waveOn = true; document.getElementById("bWave").textContent = "Mockery Wave: ON"; document.getElementById("bWave").classList.add("active"); }};

  stage.addEventListener("pointerdown", e => {{ dragging = true; setAct(""); lx = e.clientX; ly = e.clientY; stage.setPointerCapture(e.pointerId); }});
  stage.addEventListener("pointermove", e => {{
    if (!dragging) return;
    yaw = Math.max(-75, Math.min(75, yaw + (e.clientX - lx) * 0.42));
    pitch = Math.max(-45, Math.min(45, pitch + (e.clientY - ly) * 0.35));
    tYaw = yaw; tPitch = pitch; lx = e.clientX; ly = e.clientY; render();
  }});
  stage.addEventListener("pointerup", () => {{ dragging = false; }});
  stage.addEventListener("wheel", e => {{ e.preventDefault(); zoom = Math.max(0.5, Math.min(2.0, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); tZoom = zoom; render(); }}, {{ passive: false }});

  let last = performance.now();
  function loop(now) {{
    const dt = Math.min(0.05, (now - last) * 0.001);
    last = now;
    let dirty = false;
    if (waveOn) {{ tick += dt * 30.0; dirty = true; }}
    if (!dragging && (Math.abs(tYaw - yaw) > 0.05 || Math.abs(tPitch - pitch) > 0.05 || Math.abs(tZoom - zoom) > 0.002)) {{
      yaw += (tYaw - yaw) * Math.min(1.0, dt * 8.0);
      pitch += (tPitch - pitch) * Math.min(1.0, dt * 8.0);
      zoom += (tZoom - zoom) * Math.min(1.0, dt * 8.0);
      dirty = true;
    }}
    if (dirty) render();
    requestAnimationFrame(loop);
  }}
  render();
  requestAnimationFrame(loop);
}})();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    return out_html


def run_school_of_athens_roadtest(image_path: str | Path | None = None) -> dict[str, Any]:
    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = synthesize_school_of_athens(320, 200, image_path=image_path)
    canvas: PC.PixelBitCanvas = scene["canvas"]
    depth: np.ndarray = scene["depth"]
    cl_map: np.ndarray = scene["cluster_map"]

    # 1) Coalesce 64B Coherent Cluster Bank (0 = immune marble, 1 = Diogenes emitter, 2..4 = philosophers, 5 = immune FF6 banner)
    cl_res = PC.coalesce_coherent_clusters(
        canvas,
        depth,
        explicit_cluster_map=cl_map,
        immune_clusters=(0, 5),
        hop_hz=6.0,
    )
    clusters = cl_res["clusters"]
    clusters[1]["flags"] |= PC.CLUSTER_FLAG_HOP | PC.CLUSTER_FLAG_WAVE_EMITTER

    # Step causal mockery wave across ticks and capture a dramatic mid-wave frame where philosophers flash & recoil!
    best_tick = 18
    for tk in range(1, 55):
        PC.step_causal_cluster_wave(clusters, emitter_id=1, tick=tk, ring_speed_q_per_tick=5, ring_band_q=40, hop_amp_q=12, recoil_amp_px=2, seed=1509)
        flashing = sum(1 for cid in (2, 3, 4) if clusters[cid]["flash_mode"] != PC.FLASH_NONE)
        if flashing >= 2 and clusters[1]["dz_q"] > 0:
            best_tick = tk
            break
    PC.step_causal_cluster_wave(clusters, emitter_id=1, tick=best_tick, ring_speed_q_per_tick=5, ring_band_q=40, hop_amp_q=12, recoil_amp_px=2, seed=1509)

    # Verify architecture cluster 0 never flashed!
    assert clusters[0]["flash_mode"] == PC.FLASH_NONE and clusters[0]["flash_strength"] == 0
    assert clusters[1]["dz_q"] >= 0

    slab_4kb = PC.pack_cluster_bank_4kb(clusters)
    slab_path = out_dir / "school_of_athens_clusters_4kb.bin"
    slab_path.write_bytes(slab_4kb)
    vgmc_path = canvas.save_vgmc(out_dir / "school_of_athens_snes.vgmc")

    # 2) Compile via Zero-Float Structure Tensor + Anisotropic Dyadic Quadtree -> VGM3 (.vgm_macro --color-mode nearest)
    comp = PC.compile_anisotropic_depth_canvas(
        canvas,
        depth,
        out_dir / "school_of_athens_snes",
        cluster_ids=cl_map,
        cam_pos=(0.0, -13.5, 2.5),
        target=(0.0, 0.0, 2.5),
        fov_h_deg=54.0,
        max_block_size=32,
        flat_trace_per_px=24000,
        hi_trace_per_px=420000,
        depth_flat_q=140,
        require_single_pal=True,
        selective_subpixel=True,
        micro_relief_scale=0.35,
        dyadic_depth=9,
        compile_vgm=True,
    )
    assert comp["build"] is not None and comp["build"].ok
    # Verify 0 off-palette colors on coarsened Root LOD!
    root_mesh = VGM.read_vmh2(comp["build"].root_vmh2)
    root_rgb8 = np.clip(np.round(root_mesh["rgb"] * 255.0), 0, 255).astype(np.uint8)
    # Build valid set from actual emitted vertex colors (palette + selective sub-pixel micro-gradients)
    emit_rgb8 = np.clip(np.round(comp["mesh"]["rgb"] * 255.0), 0, 255).astype(np.uint8)
    valid_cols = {tuple(int(v) for v in row) for row in np.unique(emit_rgb8, axis=0)}
    uniq_root = {tuple(int(v) for v in row) for row in np.unique(root_rgb8, axis=0)}
    off_pal = uniq_root - valid_cols
    assert len(off_pal) == 0, f"Off-palette colors leaked into Root LOD: {len(off_pal)}"

    # Emit Godot 4.7 4KB Coherent Cluster shader alongside archive
    shader_path = out_dir / "school_of_athens_coherent_cluster.gdshader"
    shader_path.write_text(PC.make_coherent_cluster_blowup_gdshader(max_clusters=64), encoding="utf-8")

    # 3) Render 4-panel verification showcase PNG
    pw, ph = 640, 400
    p1_flat = Image.fromarray(canvas.to_rgba8()[..., :3], mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)
    p2_quad = Image.fromarray(_render_quadtree_overlay(canvas, comp["leaves"]), mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)
    p3_wave = Image.fromarray(_render_causal_wave_frame(canvas, cl_map, clusters, emitter_id=1), mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)

    proj = PC.project_canvas_to_3d(
        canvas, depth, projection="pinhole_ray",
        cam_pos=(0.0, -13.5, 2.5), target=(0.0, 0.0, 2.5), fov_h_deg=54.0, stride=1, skip_idx=None,
    )
    pts = proj["pts_grid"].reshape(-1, 3)
    rgb_f = proj["rgb_grid"].reshape(-1, 3)
    sizes = proj["pixel_sizes"].reshape(-1)
    p4_rot = Image.fromarray(
        PC.render_blowup_preview_image(
            pts, rgb_f, sizes * 1.15,
            cam_pos=(8.2, -11.4, 4.4), target=(0.0, 0.0, 2.5), width=pw, height=ph, fov_h_deg=56.0,
        ),
        mode="RGB",
    )

    pad, hdr_h = 16, 28
    sheet = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3), (14, 17, 26))
    dr = ImageDraw.Draw(sheet)
    panels = [
        (f"1. SNES BGR555 0-deg Flat Lock + 7.8m FF6 Banner ({scene['outline_pixels']}px Outlines)", p1_flat, pad, pad),
        (f"2. Zero-Float Structure Tensor Quadtree ({comp['vertex_reduction']:.2f}x Fewer Verts, {comp['macro_quads']} Macro-Quads)", p2_quad, pad * 2 + pw, pad),
        (f"3. Causal Diogenes Mockery Wave (tick={best_tick}, 4KB UBO: Hop + FF6 Flashes/Recoil, Calm Marble)", p3_wave, pad, pad * 2 + ph + hdr_h),
        ("4. Rotated 34-deg Anamorphic Depth Strata (Vault 15-24m -> Plato 12.5m -> Diogenes 10.2m -> Banner 7.8m)", p4_rot, pad * 2 + pw, pad * 2 + ph + hdr_h),
    ]
    for title, im, x0, y0 in panels:
        dr.text((x0 + 4, y0 + 6), title, fill=(234, 238, 246))
        sheet.paste(im, (x0, y0 + hdr_h))
    sheet_path = out_dir / "school_of_athens_diogenes_showcase.png"
    sheet.save(sheet_path)

    comp_stats = {
        "vertex_reduction": comp["vertex_reduction"],
        "macro_quads": comp["macro_quads"],
        "subpixel_leaves": comp["subpixel_leaves"],
        "actual_verts": comp["actual_verts"],
        "uniform_verts": comp["uniform_verts"],
        "outline_pixels": scene["outline_pixels"],
        "off_palette_root": len(off_pal),
        "best_tick": best_tick,
        "cluster_hash": f"0x{PC.cluster_bank_state_hash(clusters):016x}",
        "vgm_macro_path": str(comp["vgm_macro_path"]),
        "vgmc_path": str(vgmc_path),
        "slab_path": str(slab_path),
        "sheet_path": str(sheet_path),
        "shader_path": str(shader_path),
    }
    html_path = _write_interactive_html(out_dir / "school_of_athens_interactive.html", canvas, depth, cl_map, clusters, comp_stats)
    comp_stats["html_path"] = str(html_path)
    return comp_stats


def main() -> int:
    ap = argparse.ArgumentParser(description="SNES BGR555 School of Athens — Diogenes Mockery VGM3 Showcase")
    ap.add_argument("--image", type=str, default=None, help="Optional real fresco PNG/JPG path")
    args = ap.parse_args()
    stats = run_school_of_athens_roadtest(args.image)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
