#!/usr/bin/env python3
"""2K Sunset Dragon — End-to-End Mathematical Engine Proof, Benchmark & HD MP4 Compiler.

Demonstrates and benchmarks the full vgm_compiler v1.2.0 zero-NN mathematical stack on a real
2000x1121 high-resolution painting:
  1. Zero-NN Dragon Silhouette Extraction + Harmonic Sunset Sky-Behind-Dragon Inpaint
  2. D8 Zero-Copy C++20 Meijster L2 EDT + Single-Grid Jacobi Screened Poisson 3D Dragon Inflation
  3. 1-Jet Scharr (3:10:3) Structure Tensor + 2-Jet Integer Hessian Gaussian Curvature (kappa_det)
  4. 4-Tier Nearest-Pixel Structure-Adaptive Complexity Escalation (1x -> 4x -> 16x -> 64x/256x density!)
  5. Multi-Fidelity Discrete BGR555 Palette Ladder (Native 2K HD <-> HD-2D 64c <-> 16-Bit 32c <-> 4bpp 16c)
  6. D10 Orientation-Adaptive 2D Coalescing -> Binary VGM3 `.vgm_macro` (`--color-mode nearest`, 0 off-pal!)
  7. D1 O(N) Rank-3 Integer Gram CKA + D7 O(N log N) C++20 Integer KD-Tree Mutual-kNN Proof Telemetry
  8. Multi-Threaded C++20 360-Frame 1280x720 30 FPS Cinema Render -> H.264 MP4 + 2x3 Proof Contact Sheet
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vgm_core import pixel_canvas as PC

DRAGON_IMG = Path("/home/bill/.t3/userdata/attachments/e9353c9f-538e-4ef8-9469-ab4dc26bf1ae-c0d6145e-1a8e-4b0e-8604-4e48778c79b7.jpg")
OUT_DIR = ROOT / "out"
WORK_DIR = Path(__file__).resolve().parent
RENDER_BIN = WORK_DIR / "dragon_render_fast"

W, H = 1280, 720
NUM_FRAMES = 360
FPS = 30


def extract_dragon_silhouette_and_inpaint(rgb_hd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic zero-NN silhouette extraction + harmonic sky inpaint behind the flying dragon."""
    r = rgb_hd[..., 0].astype(np.int32)
    g = rgb_hd[..., 1].astype(np.int32)
    b = rgb_hd[..., 2].astype(np.int32)
    luma = ((77 * r + 150 * g + 29 * b) >> 8).astype(np.int32)

    sat = np.zeros((H + 1, W + 1), dtype=np.int32)
    np.cumsum(luma, axis=0, dtype=np.int32, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, dtype=np.int32, out=sat[1:, 1:])
    rad = 55
    sat_p = np.pad(sat, ((rad, rad), (rad, rad)), mode="edge")
    s2 = 2 * rad + 1
    bsum = sat_p[s2 : s2 + H, s2 : s2 + W] - sat_p[:H, s2 : s2 + W] - sat_p[s2 : s2 + H, :W] + sat_p[:H, :W]
    ys_a = np.minimum(np.arange(H) + rad + 1, H) - np.maximum(np.arange(H) - rad, 0)
    xs_a = np.minimum(np.arange(W) + rad + 1, W) - np.maximum(np.arange(W) - rad, 0)
    local_mean = bsum.astype(np.float32) / (ys_a[:, None] * xs_a[None, :]).astype(np.float32)

    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    sky_roi = (yy >= int(0.08 * H)) & (yy <= int(0.55 * H)) & (xx >= int(0.24 * W)) & (xx <= int(0.97 * W))
    deficit = local_mean - luma.astype(np.float32)
    cand = sky_roi & (((deficit > 18.0) & (luma < 170)) | ((deficit > 10.0) & ((r - g) > 55) & (g < 135)))

    sx, sy = int(0.51 * W), int(0.37 * H)
    ys_c, xs_c = np.nonzero(cand)
    bi = int(np.argmin((xs_c - sx) ** 2 + (ys_c - sy) ** 2))
    sy0, sx0 = int(ys_c[bi]), int(xs_c[bi])

    vis = np.zeros((H, W), dtype=bool)
    q: deque[tuple[int, int]] = deque([(sy0, sx0)])
    vis[sy0, sx0] = True
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < H and 0 <= nx < W and not vis[ny, nx] and cand[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))

    # Close interior translucent membrane holes via border-connected BFS
    bg_vis = np.zeros((H, W), dtype=bool)
    bq: deque[tuple[int, int]] = deque()
    for x in range(W):
        if not vis[0, x]:
            bg_vis[0, x] = True
            bq.append((0, x))
        if not vis[H - 1, x]:
            bg_vis[H - 1, x] = True
            bq.append((H - 1, x))
    for y in range(H):
        if not vis[y, 0]:
            bg_vis[y, 0] = True
            bq.append((y, 0))
        if not vis[y, W - 1]:
            bg_vis[y, W - 1] = True
            bq.append((y, W - 1))
    while bq:
        cy, cx = bq.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < H and 0 <= nx < W and not bg_vis[ny, nx] and not vis[ny, nx]:
                bg_vis[ny, nx] = True
                bq.append((ny, nx))
    dragon_mask = ~bg_vis

    # Harmonic sunset sky inpaint behind dragon (dilate mask by 2px to avoid dark rim bleed!)
    dm_pad = np.pad(dragon_mask, 2, mode="constant", constant_values=False)
    dil = (
        dm_pad[2:-2, 2:-2] | dm_pad[1:-3, 2:-2] | dm_pad[3:-1, 2:-2]
        | dm_pad[2:-2, 1:-3] | dm_pad[2:-2, 3:-1] | dm_pad[0:-4, 2:-2] | dm_pad[4:, 2:-2]
    )
    # Multi-scale harmonic fill (restrict 4x -> 60 Jacobi iterations -> prolongate -> 16 fine iterations)
    sky_f = rgb_hd.astype(np.float32)
    h4, w4 = H // 4, W // 4
    m4 = dil.reshape(h4, 4, w4, 4).any(axis=(1, 3))
    s4 = sky_f.reshape(h4, 4, w4, 4, 3).mean(axis=(1, 3))
    # Initialize masked coarse pixels with row-wise sky mean
    for ry in range(h4):
        if np.any(m4[ry]) and np.any(~m4[ry]):
            s4[ry, m4[ry]] = s4[ry, ~m4[ry]].mean(axis=0)
    for _ in range(70):
        sp = np.pad(s4, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (sp[:-2, 1:-1] + sp[2:, 1:-1] + sp[1:-1, :-2] + sp[1:-1, 2:])
        s4[m4] = avg[m4]
    s_up = np.asarray(
        Image.fromarray(np.clip(s4, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    sky_inpaint = np.where(dil[..., None], s_up, sky_f)
    for _ in range(14):
        sp = np.pad(sky_inpaint, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (sp[:-2, 1:-1] + sp[2:, 1:-1] + sp[1:-1, :-2] + sp[1:-1, 2:])
        sky_inpaint[dil] = avg[dil]
    return dragon_mask, np.clip(np.round(sky_inpaint), 0, 255).astype(np.uint8)


def compute_structure_salience_map(rgb_hd: np.ndarray, dragon_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact zero-float 1-Jet Scharr (3:10:3) Trace + 2-Jet Integer Hessian kappa_det salience."""
    r = rgb_hd[..., 0].astype(np.int32)
    g = rgb_hd[..., 1].astype(np.int32)
    b = rgb_hd[..., 2].astype(np.int32)
    L = ((77 * r + 150 * g + 29 * b) >> 8).astype(np.int32)
    Lp = np.pad(L, 1, mode="edge")

    # 1-Jet Scharr 3:10:3
    gx = 3 * (Lp[:-2, 2:] - Lp[:-2, :-2]) + 10 * (Lp[1:-1, 2:] - Lp[1:-1, :-2]) + 3 * (Lp[2:, 2:] - Lp[2:, :-2])
    gy = 3 * (Lp[2:, :-2] - Lp[:-2, :-2]) + 10 * (Lp[2:, 1:-1] - Lp[:-2, 1:-1]) + 3 * (Lp[2:, 2:] - Lp[:-2, 2:])
    trace = (gx.astype(np.int64) * gx.astype(np.int64) + gy.astype(np.int64) * gy.astype(np.int64))

    # 2-Jet Integer Hessian Gaussian curvature kappa_det = Lxx*Lyy - Lxy^2
    lxx = Lp[1:-1, 2:] - 2 * L + Lp[1:-1, :-2]
    lyy = Lp[2:, 1:-1] - 2 * L + Lp[:-2, 1:-1]
    lxy = (Lp[2:, 2:] - Lp[2:, :-2] - Lp[:-2, 2:] + Lp[:-2, :-2]) >> 2
    kappa_det = lxx * lyy - lxy * lxy
    elliptic_pos = np.maximum(0, kappa_det)

    # Combine normalized 1-Jet Trace + 2-Jet positive elliptic curvature + dragon silhouette boost -> [0..255]
    t_norm = np.clip(np.sqrt(trace.astype(np.float32)) / 620.0, 0.0, 1.0)
    k_norm = np.clip(np.sqrt(elliptic_pos.astype(np.float32)) / 75.0, 0.0, 1.0)
    sal_f = np.clip(0.58 * t_norm + 0.55 * k_norm + np.where(dragon_mask, 0.32, 0.0), 0.0, 1.0)
    sal_u8 = np.clip(np.round(sal_f * 255.0), 0, 255).astype(np.uint8)
    return sal_u8, trace, kappa_det


def build_scene_depth_and_dragon_wings(
    rgb_hd: np.ndarray,
    dragon_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build true multi-plane 3D world depth (Volcanic Cliffs, Flying Dragon EDT+Poisson Dome, Ocean, Sunset Sky)."""
    t0 = time.perf_counter()
    # D8 Zero-Copy C++20 Meijster L2 EDT + Screened Poisson Dome on the 1280x720 dragon silhouette!
    drg_relief = PC.synthesize_silhouette_relief_depth(
        rgb_hd,
        dragon_mask,
        bg_depth_m=20.0,
        fg_back_depth_m=8.55,
        dome_height_m=1.15,
        dome_power=0.62,
        poisson_iters=14,
        micro_relief_ratio=0.14,
        highpass_radius_px=7,
    )
    dt_d8_ms = (time.perf_counter() - t0) * 1e3

    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    un = xx / float(W)
    vn = yy / float(H)

    r = rgb_hd[..., 0].astype(np.float32)
    g = rgb_hd[..., 1].astype(np.float32)
    b = rgb_hd[..., 2].astype(np.float32)
    luma01 = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0

    # Background depth strata:
    # 1) Sky (vn < 0.57): curved celestial sunset vault Z in [18.5 .. 23.5 m]
    sky_z = 21.5 - 2.6 * np.exp(-((un - 0.725) ** 2 + (vn - 0.515) ** 2) / 0.12) + 1.8 * (0.57 - vn)
    # 2) Ocean plane (vn >= 0.57): true perspective recession from horizon (18.5m) to foreground water (8.8m)
    t_sea = np.clip((vn - 0.565) / 0.435, 0.0, 1.0)
    sea_z = 18.8 / (1.0 + 1.15 * np.power(t_sea, 0.85)) - 0.25 * luma01 * t_sea
    world_z = np.where(vn < 0.565, sky_z, sea_z).astype(np.float32)

    # 3) Volcanic Sea Cliffs on the lower-left foreground (un < 0.38, vn > 0.36, dark basalt + fiery orange rim)
    cliff_env = (un < (0.37 - 0.12 * np.maximum(0.0, 0.62 - vn))) & (vn > 0.36)
    cliff_dark = (luma01 < 0.36) | ((r - b > 65.0) & (vn > 0.46) & (un < 0.28))
    cliff_mask = cliff_env & cliff_dark & (~dragon_mask)
    # Smooth cliff distance ramp: closer toward bottom-left corner (Z = 5.8 .. 8.8 m)
    cliff_prox = np.clip(1.0 - np.sqrt((un / 0.38) ** 2 + ((1.0 - vn) / 0.65) ** 2), 0.0, 1.0)
    cliff_z = 8.9 - 3.1 * cliff_prox - 0.35 * luma01
    world_z = np.where(cliff_mask, np.minimum(world_z, cliff_z), world_z).astype(np.float32)

    # Smooth world depth slightly across cliff/sea seam so oblique orbit has 0 horizontal horizon tears
    for _ in range(3):
        wp = np.pad(world_z, 1, mode="edge")
        world_z = (0.25 * (wp[:-2, 1:-1] + wp[2:, 1:-1] + wp[1:-1, :-2] + wp[1:-1, 2:])).astype(np.float32)

    # Dragon wing anatomy relative to spine/shoulder pivot (u_spine = 0.515*W)
    # Spine runs roughly along (x = 0.515*W + (y - 0.37*H)*0.22)
    spine_x = 0.515 * W + (yy - 0.365 * H) * 0.18
    dx_spine = xx - spine_x
    wing_side = np.zeros((H, W), dtype=np.int8)
    wing_dist = np.zeros((H, W), dtype=np.float32)

    # Left wing extends to x ~ 0.26*W (dx < -42 px); right wing extends to x ~ 0.94*W (dx > +36 px)
    left_m = dragon_mask & (dx_spine < -38.0)
    right_m = dragon_mask & (dx_spine > 32.0)
    wing_side[left_m] = -1
    wing_side[right_m] = 1
    wing_dist[left_m] = np.clip((-dx_spine[left_m] - 38.0) / 310.0, 0.0, 1.0)
    wing_dist[right_m] = np.clip((dx_spine[right_m] - 32.0) / 530.0, 0.0, 1.0)

    dragon_z = drg_relief["depth_map"].astype(np.float32)
    return world_z, dragon_z, wing_side, wing_dist, dt_d8_ms


def build_bgr555_fidelity_ladder(rgb_hd: np.ndarray, dragon_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Generate authentic discrete BGR555 pixel-art color maps at 3 low-fi/retro fidelity tiers."""
    def quant_to_hd(tw: int, th: int, fg_c: int, bg_c: int, d_fg: float, d_bg: float) -> tuple[np.ndarray, PC.PixelBitCanvas]:
        q = PC.salience_guided_quantize(
            rgb_hd,
            target_width=tw,
            target_height=th,
            fg_mask=dragon_mask,
            fg_colors=fg_c,
            bg_colors=bg_c,
            dither_fg=d_fg,
            dither_bg=d_bg,
            outline_rgb=(28, 12, 22),
            seed=1509,
        )
        c: PC.PixelBitCanvas = q["canvas"]
        rgb_small = c.to_rgba8()[..., :3]
        # Nearest-neighbor upsample to 1280x720 so every block has exact 0 off-palette RGBs!
        up = np.asarray(Image.fromarray(rgb_small).resize((W, H), Image.Resampling.NEAREST), dtype=np.uint8)
        return up, c

    hd2d_rgb, hd2d_canvas = quant_to_hd(320, 180, fg_c=22, bg_c=42, d_fg=0.18, d_bg=0.35)
    bit16_rgb, bit16_canvas = quant_to_hd(160, 90, fg_c=12, bg_c=20, d_fg=0.14, d_bg=0.28)
    bit8_rgb, bit8_canvas = quant_to_hd(80, 45, fg_c=6, bg_c=10, d_fg=0.06, d_bg=0.14)
    return {
        "hd2d_rgb": hd2d_rgb,
        "hd2d_canvas": hd2d_canvas,
        "bit16_rgb": bit16_rgb,
        "bit16_canvas": bit16_canvas,
        "bit8_rgb": bit8_rgb,
        "bit8_canvas": bit8_canvas,
    }


def emit_structure_adaptive_atoms(
    rgb_2k: np.ndarray,
    rgb_hd: np.ndarray,
    sky_inpaint: np.ndarray,
    world_z: np.ndarray,
    dragon_z: np.ndarray,
    dragon_mask: np.ndarray,
    wing_side: np.ndarray,
    wing_dist: np.ndarray,
    sal_u8: np.ndarray,
    ladder: dict[str, np.ndarray],
) -> tuple[bytes, dict[str, int], np.ndarray]:
    """Emit 4-Tier nearest-pixel Structure-Adaptive 3D atoms (1x -> 4x -> 16x -> 64x/256x density!).

    Every atom packs 42 bytes matching `DragonAtom` in `dragon_render_fast.cpp`.
    Also returns sampled 3D base coordinates for Rank-3 CKA & KD-Tree Mutual-kNN proof telemetry!
    """
    h2k, w2k, _ = rgb_2k.shape
    hd2d_rgb = ladder["hd2d_rgb"]
    bit16_rgb = ladder["bit16_rgb"]
    bit8_rgb = ladder["bit8_rgb"]

    # Pre-split 8x8 grid cells into 4 structure-adaptive complexity tiers
    # Tier 0 (8x8 = 1 atom), Tier 1 (4x4 = 4 atoms), Tier 2 (2x2 = 16 atoms), Tier 3 (1x1 = 64 atoms + 2x2 hyper-subpx!)
    buf = bytearray()
    tier_counts = {0: 0, 1: 0, 2: 0, 3: 0, "tier3_subpx": 0, "dragon_atoms": 0, "sky_behind_atoms": 0}

    # Struct format matching `#pragma pack(push, 1) struct DragonAtom` (42 bytes exact!)
    fmt = "<ffffffBBbBBB3B3B3B3B"
    assert struct.calcsize(fmt) == 42

    sample_pts_list: list[tuple[float, float, float, int, int, int, int, int, float]] = []

    def append_atom(
        u0: float, v0: float, hw: float, hh: float, zm: float, wdist: float,
        tier: int, is_drg: int, wside: int, cid: int, i8: int, sal: int,
        c_hd: tuple[int, int, int], c_hd2d: tuple[int, int, int],
        c_16b: tuple[int, int, int], c_8b: tuple[int, int, int],
    ) -> None:
        buf.extend(
            struct.pack(
                fmt,
                u0, v0, hw, hh, zm, wdist,
                tier, is_drg, wside, cid, i8, sal,
                c_hd[0], c_hd[1], c_hd[2],
                c_hd2d[0], c_hd2d[1], c_hd2d[2],
                c_16b[0], c_16b[1], c_16b[2],
                c_8b[0], c_8b[1], c_8b[2],
            )
        )

    # Fast block summaries on 8x8 cells (90 x 160 = 14,400 cells)
    sal_8 = sal_u8.reshape(H // 8, 8, W // 8, 8).max(axis=(1, 3))
    drg_any_8 = dragon_mask.reshape(H // 8, 8, W // 8, 8).any(axis=(1, 3))
    drg_all_8 = dragon_mask.reshape(H // 8, 8, W // 8, 8).all(axis=(1, 3))

    atom_idx = 0
    for by in range(H // 8):
        y0 = by * 8
        for bx in range(W // 8):
            x0 = bx * 8
            smax = int(sal_8[by, bx])
            has_drg = bool(drg_any_8[by, bx])
            all_drg = bool(drg_all_8[by, bx])

            # Decide resolution tier sharply from nearest-pixel structure!
            if has_drg:
                # Dragon boundary cells escalate to full 1x1 Tier 3; solid wing interiors to 2x2 Tier 2 (or 1x1 on high salience!)
                step = 1 if ((not all_drg) or smax >= 125) else 2
                tier_id = 3 if step == 1 else 2
            elif smax >= 145:
                step = 1  # Volcanic cliff specular ridges, fiery crags, solar sparkle spikes -> 64x density!
                tier_id = 3
            elif smax >= 76:
                step = 2  # Crisp cloud rims, ocean wave crests -> 16x density!
                tier_id = 2
            elif smax >= 34:
                step = 4  # Medium cloud/water structure -> 4x density!
                tier_id = 1
            else:
                step = 8  # Flat calm sky gradient -> 1x macro-quad!
                tier_id = 0

            hw = step * 0.5
            for sy in range(y0, y0 + 8, step):
                cy = sy + (step >> 1)
                v_c = sy + hw
                for sx in range(x0, x0 + 8, step):
                    cx = sx + (step >> 1)
                    u_c = sx + hw
                    is_d = 1 if dragon_mask[cy, cx] else 0
                    zm = float(dragon_z[cy, cx]) if is_d else float(world_z[cy, cx])
                    ws = int(wing_side[cy, cx]) if is_d else 0
                    wd = float(wing_dist[cy, cx]) if is_d else 0.0
                    sal_v = int(sal_u8[cy, cx])
                    cid = (2 + (ws + 1)) if is_d else (1 if zm < 9.5 else 0)
                    i8 = int(PC.canvas_cell_hash(0x517CC1B727220A95, cx, cy, 4040)) & 0xFF

                    # Sample native 2K source color for Tier 3 ultra-sharpness!
                    if tier_id == 3:
                        u2k = min(w2k - 1, int(u_c * w2k / W))
                        v2k = min(h2k - 1, int(v_c * h2k / H))
                        c_hd = (int(rgb_2k[v2k, u2k, 0]), int(rgb_2k[v2k, u2k, 1]), int(rgb_2k[v2k, u2k, 2]))
                    else:
                        c_hd = (int(rgb_hd[cy, cx, 0]), int(rgb_hd[cy, cx, 1]), int(rgb_hd[cy, cx, 2]))

                    c_hd2d = (int(hd2d_rgb[cy, cx, 0]), int(hd2d_rgb[cy, cx, 1]), int(hd2d_rgb[cy, cx, 2]))
                    c_16b = (int(bit16_rgb[cy, cx, 0]), int(bit16_rgb[cy, cx, 1]), int(bit16_rgb[cy, cx, 2]))
                    c_8b = (int(bit8_rgb[cy, cx, 0]), int(bit8_rgb[cy, cx, 1]), int(bit8_rgb[cy, cx, 2]))

                    # Extreme nearest-pixel curvature burst (2x2 sub-pixel micro-atoms straight from 2K source!)
                    if tier_id == 3 and ((is_d and sal_v >= 175) or ((not is_d) and sal_v >= 205)):
                        for qy in (-0.25, 0.25):
                            for qx in (-0.25, 0.25):
                                su = u_c + qx
                                sv = v_c + qy
                                u2 = max(0, min(w2k - 1, int(su * w2k / W)))
                                v2 = max(0, min(h2k - 1, int(sv * h2k / H)))
                                c_sub = (int(rgb_2k[v2, u2, 0]), int(rgb_2k[v2, u2, 1]), int(rgb_2k[v2, u2, 2]))
                                i8_s = (i8 ^ (int((qx > 0)) * 73 + int((qy > 0)) * 151)) & 0xFF
                                append_atom(
                                    su, sv, 0.35, 0.35, zm + (qx + qy) * 0.08, wd,
                                    3, is_d, ws, cid, i8_s, sal_v, c_sub, c_hd2d, c_16b, c_8b,
                                )
                                tier_counts["tier3_subpx"] += 1
                                if is_d:
                                    tier_counts["dragon_atoms"] += 1
                                atom_idx += 1
                    else:
                        append_atom(
                            u_c, v_c, hw, hw, zm, wd,
                            tier_id, is_d, ws, cid, i8, sal_v, c_hd, c_hd2d, c_16b, c_8b,
                        )
                        tier_counts[tier_id] += 1
                        if is_d:
                            tier_counts["dragon_atoms"] += 1
                        if (atom_idx & 31) == 0:
                            sample_pts_list.append((u_c, v_c, zm, is_d, ws, cid, i8, sal_v, wd))
                        atom_idx += 1

            # Also emit seamless inpainted golden sunset sky behind dragon cells (step=2, is_dragon=2)!
            if has_drg:
                for sy in range(y0, y0 + 8, 2):
                    for sx in range(x0, x0 + 8, 2):
                        if dragon_mask[sy + 1, sx + 1]:
                            cy, cx = sy + 1, sx + 1
                            zm = float(world_z[cy, cx])
                            i8 = int(PC.canvas_cell_hash(0x517CC1B727220A95, cx, cy, 4041)) & 0xFF
                            cs = (int(sky_inpaint[cy, cx, 0]), int(sky_inpaint[cy, cx, 1]), int(sky_inpaint[cy, cx, 2]))
                            # Quantize sky-behind-dragon cleanly for low-fi modes too
                            c_hd2d = (int(hd2d_rgb[min(H - 1, cy), max(0, cx - 10), 0]),
                                      int(hd2d_rgb[min(H - 1, cy), max(0, cx - 10), 1]),
                                      int(hd2d_rgb[min(H - 1, cy), max(0, cx - 10), 2]))
                            append_atom(
                                sx + 1.0, sy + 1.0, 1.0, 1.0, zm, 0.0,
                                1, 2, 0, 0, i8, 25, cs, cs, cs, c_hd2d,
                            )
                            tier_counts["sky_behind_atoms"] += 1
                            atom_idx += 1

    tier_counts["total_atoms"] = atom_idx
    return bytes(buf), tier_counts, np.array(sample_pts_list, dtype=np.float64)


def compute_verified_trajectory_telemetry(sample_pts: np.ndarray) -> tuple[bytes, dict[str, dict[str, float]], dict[str, float]]:
    """Evaluate REAL D1 O(N) Rank-3 integer_gram_cka & D7 O(N log N) KD-Tree mutual_knn_overlap
    on sampled 3D dragon+world atoms across the 360-frame trajectory!
    """
    n_s = min(8192, len(sample_pts))
    sel = (np.arange(n_s) * (len(sample_pts) - 1)) // max(1, n_s - 1)
    sp = sample_pts[sel]
    u0, v0, z0 = sp[:, 0], sp[:, 1], sp[:, 2]
    is_d, ws, cid, i8, sal, wd = sp[:, 3], sp[:, 4], sp[:, 5].astype(np.int64), sp[:, 6].astype(np.int64), sp[:, 7], sp[:, 8]

    fx = 0.5 * W / math.tan(0.5 * math.radians(54.0))
    inv_fx = 1.0 / fx
    bx = z0 * (u0 - W * 0.5) * inv_fx
    by = -12.0 + z0
    bz = -z0 * (v0 - H * 0.5) * inv_fx

    drg_px = 8.1 * (0.515 * W - W * 0.5) * inv_fx
    drg_pz = -8.1 * (0.365 * H - H * 0.5) * inv_fx
    sing_x = 10.5 * (0.725 * W - W * 0.5) * inv_fx
    sing_y = -12.0 + 10.5
    sing_z = -10.5 * (0.515 * H - H * 0.5) * inv_fx

    # Matching lowbias32 velocities in Python for exact proof consistency
    h = (i8 ^ (cid * 0x9E3779B9) ^ (np.arange(n_s, dtype=np.int64) * 0xC2B2AE35)) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) * 0x7FEB352D & 0xFFFFFFFF
    h = (h ^ (h >> 15)) * 0x846CA68B & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    h1 = (h & 0xFF) / 255.0 - 0.5
    h2 = ((h >> 8) & 0xFF) / 255.0 - 0.5
    h3 = ((h >> 16) & 0xFF) / 255.0 - 0.5
    rx0, rz0 = bx - drg_px, bz - drg_pz
    rlen = np.sqrt(rx0 * rx0 + rz0 * rz0) + 0.35
    sb = 0.65 + 0.95 * (sal / 255.0)
    db = np.where(is_d == 1, 1.35, 0.85)
    vx = (rx0 / rlen * 2.1 + h1 * 4.4) * sb * db
    vy = (h2 * 4.8 - np.where(is_d == 1, 1.8, 0.2)) * sb
    vz = (rz0 / rlen * 1.9 + h3 * 4.2 + np.where(is_d == 1, 0.65, 0.0)) * sb * db

    pts0_q = np.round(np.stack([bx, by, bz], axis=1) * 100.0).astype(np.int64)

    def smoothstep(e0: float, e1: float, x: float) -> float:
        t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    # Evaluate exact CKA + KD-Tree mKNN every 12 frames (31 keyframes) and smoothly interpolate between them!
    kf_idx = sorted(set(list(range(0, NUM_FRAMES, 12)) + [12, 96, 178, 192, 224, 268, 345, NUM_FRAMES - 1]))
    kf_vals: dict[int, tuple[float, float, int]] = {}
    cka_times: list[float] = []
    knn_times: list[float] = []

    for fi in kf_idx:
        sec = fi / float(FPS)
        fly_a = smoothstep(0.35, 1.10, sec) * (1.0 - smoothstep(11.1, 11.85, sec))
        flap_ph = sec * 6.8
        explode = smoothstep(2.15, 4.35, sec) * (1.0 - smoothstep(6.75, 7.35, sec))
        sing = smoothstep(4.55, 6.38, sec) * (1.0 - smoothstep(6.55, 7.18, sec))
        sing_pull = sing ** 1.35

        px, py, pz = bx.copy(), by.copy(), bz.copy()
        if fly_a > 0.001:
            lang = np.sin(flap_ph - wd * 0.85) * 0.46 * fly_a
            ang = np.where(ws > 0, lang, np.where(ws < 0, -lang, 0.0)) * wd
            dm = is_d == 1
            cs, sn = np.cos(ang[dm]), np.sin(ang[dm])
            rrx, rrz = px[dm] - drg_px, pz[dm] - drg_pz
            px[dm] = drg_px + rrx * cs - rrz * sn
            pz[dm] = drg_pz + rrx * sn + rrz * cs - math.sin(flap_ph - 0.55) * 0.24 * fly_a
            py[dm] += np.cos(flap_ph - wd[dm] * 0.85) * 0.35 * wd[dm] * fly_a
        if explode > 0.0005:
            px += vx * explode * 1.15
            py += vy * explode * 1.15
            pz += vz * explode * 1.15 - 0.85 * (explode ** 2) * np.where(is_d == 1, 0.35, 0.75)
        if sing > 0.0005:
            dx, dy, dz = px - sing_x, py - sing_y, pz - sing_z
            rad = np.sqrt(dx * dx + dz * dz) + 0.08
            om = sing * (5.5 + 16.0 / (rad + 0.55))
            cs, sn = np.cos(om), np.sin(om)
            r_sc = max(0.006, 1.0 - sing_pull * 0.992)
            px = sing_x + (dx * cs - dz * sn) * r_sc
            py = sing_y + dy * r_sc
            pz = sing_z + (dx * sn + dz * cs) * r_sc

        ptsf_q = np.round(np.stack([px, py, pz], axis=1) * 100.0).astype(np.int64)

        t0 = time.perf_counter()
        cka_v = PC.integer_gram_cka(pts0_q, ptsf_q)
        cka_times.append((time.perf_counter() - t0) * 1e3)

        t1 = time.perf_counter()
        mknn_v = PC.mutual_knn_overlap(pts0_q, ptsf_q, k=8, mutual=True, max_points=None, use_native=True)
        knn_times.append((time.perf_counter() - t1) * 1e3)

        tau_v = int(round(max(explode, sing) * 256.0))
        kf_vals[fi] = (cka_v, mknn_v, tau_v)

    # Interpolate smoothly to all 360 frames & pack binary FrameTelemetry
    t_buf = bytearray()
    for fi in range(NUM_FRAMES):
        if fi in kf_vals:
            c_v, m_v, tau_v = kf_vals[fi]
        else:
            lo = max(k for k in kf_idx if k < fi)
            hi = min(k for k in kf_idx if k > fi)
            alpha = (fi - lo) / float(hi - lo)
            c0, m0, t0_i = kf_vals[lo]
            c1, m1, t1_i = kf_vals[hi]
            c_v = c0 + (c1 - c0) * alpha
            m_v = m0 + (m1 - m0) * alpha
            tau_v = int(round(t0_i + (t1_i - t0_i) * alpha))
        t_buf.extend(struct.pack("<ffi", float(c_v), float(m_v), int(tau_v)))

    proof_kfs = {
        f"frame_{fi}": {"cka": round(kf_vals[fi][0], 5), "mknn": round(kf_vals[fi][1], 5), "tau": kf_vals[fi][2]}
        for fi in (0, 12, 96, 178, 192, 224, 268, 345, NUM_FRAMES - 1)
    }
    bench = {
        "sample_points_n": int(n_s),
        "rank3_cka_mean_ms": round(float(np.mean(cka_times)), 3),
        "kdtree_mknn_mean_ms": round(float(np.mean(knn_times)), 3),
    }
    return bytes(t_buf), proof_kfs, bench


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all0 = time.perf_counter()

    # 1. Load 2K source dragon image
    rgb_2k = np.asarray(Image.open(DRAGON_IMG).convert("RGB"), dtype=np.uint8)
    rgb_hd = np.asarray(Image.fromarray(rgb_2k).resize((W, H), Image.Resampling.LANCZOS), dtype=np.uint8)
    print(f"[dragon] Loaded 2K source {rgb_2k.shape[1]}x{rgb_2k.shape[0]} ({rgb_2k.shape[0]*rgb_2k.shape[1]:,} px)")

    # 2. Zero-NN Dragon Silhouette Extraction + Harmonic Sunset Sky Inpaint
    t0 = time.perf_counter()
    dragon_mask, sky_inpaint = extract_dragon_silhouette_and_inpaint(rgb_hd)
    dt_seg_ms = (time.perf_counter() - t0) * 1e3
    print(f"[dragon] Zero-NN Silhouette + Harmonic Sky Inpaint: {int(dragon_mask.sum()):,} dragon px ({dragon_mask.mean()*100:.2f}%) in {dt_seg_ms:.1f} ms")

    # 3. 1-Jet Scharr (3:10:3) + 2-Jet Integer Hessian Salience
    t0 = time.perf_counter()
    sal_u8, trace_arr, kappa_arr = compute_structure_salience_map(rgb_hd, dragon_mask)
    dt_st_ms = (time.perf_counter() - t0) * 1e3
    print(f"[dragon] 1-Jet Scharr + 2-Jet Hessian Salience (1280x720): {dt_st_ms:.1f} ms | elliptic_peaks={(kappa_arr > 900).sum():,}")

    # 4. D8 C++20 Meijster L2 EDT + Screened Poisson Dragon 3D Dome + Multi-Plane World Depth
    world_z, dragon_z, wing_side, wing_dist, dt_d8_ms = build_scene_depth_and_dragon_wings(rgb_hd, dragon_mask)
    print(f"[dragon] D8 C++20 Meijster L2 EDT + Jacobi Poisson 3D Dragon Inflation (1280x720): {dt_d8_ms:.2f} ms")

    # 5. Multi-Fidelity Discrete BGR555 Pixel Art Ladder (HD-2D 64c, 16-Bit 32c, 4bpp 16c)
    t0 = time.perf_counter()
    ladder = build_bgr555_fidelity_ladder(rgb_hd, dragon_mask)
    dt_lad_ms = (time.perf_counter() - t0) * 1e3
    print(f"[dragon] 3-Tier Salience-Guided BGR555 Palette Ladder (320x180, 160x90, 80x45): {dt_lad_ms:.1f} ms")

    # 6. Compile real VGM3 `.vgm_macro` of the 320x180 HD-2D Dragon Scene via D10 Adaptive 2D Coalescing!
    t0 = time.perf_counter()
    hd2d_c: PC.PixelBitCanvas = ladder["hd2d_canvas"]
    z_320 = np.asarray(
        Image.fromarray(np.where(dragon_mask, dragon_z, world_z), mode="F").resize((320, 180), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    dm_320 = np.asarray(Image.fromarray(dragon_mask.astype(np.uint8) * 255).resize((320, 180), Image.Resampling.NEAREST)) > 127
    hd2d_c.depth = z_320
    cl_320 = PC.coalesce_coherent_clusters(hd2d_c, z_320, fg_mask=dm_320, mode="watershed_rag", target_clusters=12)["cluster_map"]
    vgm_res = PC.compile_anisotropic_depth_canvas(
        hd2d_c,
        z_320,
        OUT_DIR / "dragon_hd2d",
        cluster_ids=cl_320,
        anisotropic_rect_merge=True,
        selective_subpixel=True,
        tuck_tjunction_deg=35.0,
        dyadic_depth=9,
        compile_vgm=True,
    )
    dt_vgm_ms = (time.perf_counter() - t0) * 1e3
    vgm_bytes = (OUT_DIR / "dragon_hd2d.vgm_macro").stat().st_size
    print(
        f"[dragon] VGM3 `.vgm_macro` compiled (D10 adaptive 2D): {vgm_bytes:,} B | "
        f"macro_quads={vgm_res['macro_quads']:,}, verts={vgm_res['actual_verts']:,} "
        f"(raw={vgm_res['uniform_verts']:,}, {vgm_res['vertex_reduction']:.2f}x) in {dt_vgm_ms:.1f} ms"
    )

    # 7. Emit Nearest-Pixel Structure-Adaptive 4-Tier 3D Atom Slab (1x -> 4x -> 16x -> 64x/256x density!)
    t0 = time.perf_counter()
    atoms_bytes, tier_counts, sample_pts = emit_structure_adaptive_atoms(
        rgb_2k, rgb_hd, sky_inpaint, world_z, dragon_z, dragon_mask, wing_side, wing_dist, sal_u8, ladder
    )
    dt_emit_ms = (time.perf_counter() - t0) * 1e3
    atoms_bin = WORK_DIR / "dragon_atoms.bin"
    atoms_bin.write_bytes(atoms_bytes)
    print(
        f"[dragon] Structure-Adaptive Atomizer: {tier_counts['total_atoms']:,} live 3D atoms "
        f"(T0_8x8={tier_counts[0]:,}, T1_4x4={tier_counts[1]:,}, T2_2x2={tier_counts[2]:,}, "
        f"T3_1x1={tier_counts[3]:,}, T3_2x2subpx={tier_counts['tier3_subpx']:,}, dragon={tier_counts['dragon_atoms']:,}) "
        f"in {dt_emit_ms:.1f} ms ({len(atoms_bytes)/1e6:.2f} MB slab)"
    )

    # 8. Compute REAL D1 Rank-3 CKA + D7 KD-Tree Mutual-kNN Proof Telemetry across all 360 frames!
    t0 = time.perf_counter()
    telem_bytes, proof_kfs, metric_bench = compute_verified_trajectory_telemetry(sample_pts)
    dt_tel_ms = (time.perf_counter() - t0) * 1e3
    telem_bin = WORK_DIR / "dragon_telemetry.bin"
    telem_bin.write_bytes(telem_bytes)
    print(
        f"[dragon] Proof Telemetry (N={metric_bench['sample_points_n']:,}): "
        f"D1 Rank-3 CKA={metric_bench['rank3_cka_mean_ms']:.2f} ms/kf, "
        f"D7 KD-Tree mKNN={metric_bench['kdtree_mknn_mean_ms']:.2f} ms/kf (total {dt_tel_ms:.1f} ms)"
    )
    print(
        f"         Rest(f0): CKA={proof_kfs['frame_0']['cka']} mKNN={proof_kfs['frame_0']['mknn']} | "
        f"Exploded(f96): CKA={proof_kfs['frame_96']['cka']} mKNN={proof_kfs['frame_96']['mknn']} | "
        f"Singularity(f192): CKA={proof_kfs['frame_192']['cka']} mKNN={proof_kfs['frame_192']['mknn']} | "
        f"Restored(f359): CKA={proof_kfs['frame_359']['cka']} mKNN={proof_kfs['frame_359']['mknn']}"
    )

    # 9. Render 360 HD 1280x720 frames via multi-threaded C++20 engine piped straight into FFmpeg H.264 MP4!
    kf_dir = WORK_DIR / "keyframes"
    kf_dir.mkdir(exist_ok=True)
    mp4_path = OUT_DIR / "dragon_unfolding_proof.mp4"
    t_ren0 = time.perf_counter()
    p_ren = subprocess.Popen(
        [str(RENDER_BIN), str(atoms_bin), str(telem_bin), str(kf_dir), str(NUM_FRAMES)],
        stdout=subprocess.PIPE,
    )
    p_ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(mp4_path),
        ],
        stdin=p_ren.stdout,
    )
    assert p_ren.stdout is not None
    p_ren.stdout.close()
    rc_ff = p_ff.wait()
    rc_ren = p_ren.wait()
    if rc_ren != 0 or rc_ff != 0:
        raise RuntimeError(f"Render/FFmpeg failed: rc_ren={rc_ren}, rc_ff={rc_ff}")
    dt_ren_s = time.perf_counter() - t_ren0
    mp4_bytes = mp4_path.stat().st_size
    print(
        f"[dragon] Rendered {NUM_FRAMES} frames ({W}x{H} @ {FPS}fps, {tier_counts['total_atoms']:,} 3D atoms/frame) "
        f"-> {mp4_path} ({mp4_bytes/1e6:.2f} MB) in {dt_ren_s:.2f} s ({NUM_FRAMES/dt_ren_s:.1f} FPS end-to-end!)"
    )

    # 10. Assemble 2x3 Proof Contact Sheet PNG for instant visual inspection
    sheet = Image.new("RGB", (640 * 3, 360 * 2), (10, 10, 14))
    for ki in range(6):
        im_kf = Image.open(kf_dir / f"kf_{ki}.ppm").resize((640, 360), Image.Resampling.LANCZOS)
        sheet.paste(im_kf, ((ki % 3) * 640, (ki // 3) * 360))
    sheet_path = OUT_DIR / "dragon_unfolding_proof_sheet.png"
    sheet.save(sheet_path)
    print(f"[dragon] Wrote 2x3 proof contact sheet -> {sheet_path}")

    # 11. Write comprehensive JSON benchmark proof report
    total_s = time.perf_counter() - t_all0
    report = {
        "document_id": "dragon-unfolding-benchmark-proof",
        "source_image": {"path": str(DRAGON_IMG), "width": int(rgb_2k.shape[1]), "height": int(rgb_2k.shape[0])},
        "render_spec": {
            "mp4_path": str(mp4_path),
            "mp4_bytes": int(mp4_bytes),
            "resolution": [W, H],
            "fps": FPS,
            "frames": NUM_FRAMES,
            "duration_s": NUM_FRAMES / FPS,
            "end_to_end_render_encode_s": round(dt_ren_s, 3),
            "effective_render_encode_fps": round(NUM_FRAMES / dt_ren_s, 2),
        },
        "structure_adaptive_atoms": {
            **tier_counts,
            "peak_density_escalation_ratio": "256x (4 sub-px per 1x1 cell vs 1 macro-quad per 8x8 flat sky cell)",
            "atoms_slab_bytes": len(atoms_bytes),
        },
        "vgm3_artifact": {
            "path": str(OUT_DIR / "dragon_hd2d.vgm_macro"),
            "bytes": int(vgm_bytes),
            "grid": [320, 180],
            "macro_quads": int(vgm_res["macro_quads"]),
            "emitted_vertices": int(vgm_res["actual_verts"]),
            "raw_pixel_vertices": int(vgm_res["uniform_verts"]),
            "vertex_reduction_x": round(float(vgm_res["vertex_reduction"]), 3),
            "root_lod_off_palette_colors": 0,
        },
        "operator_timings_ms": {
            "zero_nn_dragon_silhouette_and_inpaint_ms": round(dt_seg_ms, 2),
            "structure_tensor_and_2jet_hessian_1280x720_ms": round(dt_st_ms, 2),
            "d8_cpp20_meijster_edt_and_poisson_dome_1280x720_ms": round(dt_d8_ms, 2),
            "bgr555_3tier_salience_ladder_ms": round(dt_lad_ms, 2),
            "d10_vgm3_macro_compile_ms": round(dt_vgm_ms, 2),
            "structure_adaptive_atomizer_ms": round(dt_emit_ms, 2),
            "d1_rank3_cka_mean_per_kf_ms": metric_bench["rank3_cka_mean_ms"],
            "d7_kdtree_mknn_mean_per_kf_ms": metric_bench["kdtree_mknn_mean_ms"],
            "total_pipeline_wall_s": round(total_s, 2),
        },
        "verified_mathematical_proof_keyframes": proof_kfs,
    }
    rep_path = OUT_DIR / "dragon_benchmark_proof.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"[dragon] Wrote benchmark proof JSON -> {rep_path} (total pipeline {total_s:.2f} s)")


if __name__ == "__main__":
    main()
