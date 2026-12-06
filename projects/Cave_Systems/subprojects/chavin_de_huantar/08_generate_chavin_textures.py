"""Step 3b (Chavín de Huántar) — Procedural 1024x1024 Chavín OpenPBR Texture Suite (`08_generate_chavin_textures.py`).

Generates 12 museum-grade, tileable/register-calibrated 1024x1024 Albedo + Tangent-Space Normal +
Roughness PBR texture sets grounded in `blueprints/chavin_material_craft_spec.json` (Kembel 2008 +
Kolar et al. 2012 + Gotsis 2002):
  1. `chavin_ashlar_warm`        — Signature Chavín alternating thick-and-thin quartzite/sandstone ashlar
  2. `chavin_ashlar_dark`        — Coarse basal andesite/dark quartzite retaining courses
  3. `chavin_white_granite`      — Cordillera Blanca pale granite + incised South Portal fret bands
  4. `chavin_black_limestone`    — Dark slate-black limestone + calcite veins + incised North Portal relief
  5. `chavin_plaza_sandstone`    — Warm yellow-buff Circular Plaza & Plaza Mayor flagstones
  6. `chavin_circular_orthostat` — Scroll-slice carved processional feline & San Pedro cactus granite frieze
  7. `chavin_gallery_stone`      — Damp subterranean corbelled masonry + irregular acoustic relief & lime patina
  8. `chavin_gallery_floor`      — Worn dark subterranean corridor paving slabs
  9. `chavin_lanzon_granite`     — 4.53 m Lanzón Great Image relief-carved pale granite (fanged mouth, eyes, serpents)
 10. `chavin_duct_stone`         — Dark stone acoustic duct / ventilation lining
 11. `chavin_canal_water`        — Laminar directional flowing Rocas canal water (R=0.04..0.06, ΔR >= 0.78)
 12. `chavin_valley_earth`       — High-altitude Conchucos terraced earth & dry mountain turf

Emits:
  - `textures/<slot>_{albedo,normal,rough}.png`
  - `textures/texture_manifest.json`
  - `qa_audit/chavin_texture_sheet.png` (visual QA contact sheet of all 12 Albedo + Normal pairs)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

SUB_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/chavin_de_huantar")
TEX_DIR = SUB_ROOT / "textures"
QA_DIR = SUB_ROOT / "qa_audit"
RES = 1024


# ---------------------------------------------------------------------------
# Fast Tileable Procedural Noise & Normal Map Helpers
# ---------------------------------------------------------------------------
def tileable_fbm(res: int, octaves: list[tuple[int, float]], seed: int = 1) -> np.ndarray:
    """Strictly periodic 2D multi-octave value noise via periodic Fourier / upsampled grid interpolation."""
    rng = np.random.default_rng(seed)
    out = np.zeros((res, res), dtype=np.float32)
    w_sum = 0.0
    yy, xx = np.mgrid[0:res, 0:res]
    for freq, amp in octaves:
        f = max(2, int(freq))
        grid = rng.uniform(0.0, 1.0, (f, f)).astype(np.float32)
        # Bilinear periodic sampling with smoothstep quintic interpolation
        fx = (xx / res) * f
        fy = (yy / res) * f
        x0 = np.floor(fx).astype(np.int32) % f
        y0 = np.floor(fy).astype(np.int32) % f
        x1 = (x0 + 1) % f
        y1 = (y0 + 1) % f
        tx = fx - np.floor(fx)
        ty = fy - np.floor(fy)
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)
        v00 = grid[y0, x0]
        v10 = grid[y0, x1]
        v01 = grid[y1, x0]
        v11 = grid[y1, x1]
        val = (v00 * (1.0 - sx) + v10 * sx) * (1.0 - sy) + (v01 * (1.0 - sx) + v11 * sx) * sy
        out += val * amp
        w_sum += amp
    return (out / max(1e-6, w_sum)).astype(np.float32)


def height_to_normal(height: np.ndarray, strength: float = 4.0) -> np.ndarray:
    """Convert periodic heightfield [0..1] to OpenGL tangent-space RGB normal map [0..255]."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -gx
    ny = gy  # OpenGL +Y up
    nz = np.ones_like(height, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv) * 0.5 + 0.5, (ny * inv) * 0.5 + 0.5, (nz * inv) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_pbr_set(slot: str, albedo_f: np.ndarray, height_f: np.ndarray, rough_f: np.ndarray, norm_strength: float = 4.0) -> dict[str, str]:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    alb_u8 = np.clip(albedo_f * 255.0, 0, 255).astype(np.uint8)
    nrm_u8 = height_to_normal(height_f, strength=norm_strength)
    rgh_u8 = np.clip(rough_f * 255.0, 0, 255).astype(np.uint8)
    p_alb = TEX_DIR / f"{slot}_albedo.png"
    p_nrm = TEX_DIR / f"{slot}_normal.png"
    p_rgh = TEX_DIR / f"{slot}_rough.png"
    Image.fromarray(alb_u8, "RGB").save(p_alb)
    Image.fromarray(nrm_u8, "RGB").save(p_nrm)
    Image.fromarray(rgh_u8, "L").save(p_rgh)
    return {"albedo": str(p_alb), "normal": str(p_nrm), "rough": str(p_rgh)}


def build_coursed_ashlar(
    course_heights: list[int],
    cols_per_course: list[int],
    base_rgb: tuple[float, float, float],
    var_rgb: tuple[float, float, float],
    mortar_rgb: tuple[float, float, float],
    rough_range: tuple[float, float],
    *,
    joint_px: int = 5,
    lichen: float = 0.0,
    damp_streaks: float = 0.0,
    efflorescence: float = 0.0,
    seed: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Authentic Chavín alternating thick-and-thin ashlar masonry generator (strictly periodic)."""
    rng = np.random.default_rng(seed)
    n_micro = tileable_fbm(RES, [(16, 0.35), (48, 0.35), (128, 0.30)], seed=seed + 1)
    n_macro = tileable_fbm(RES, [(4, 0.50), (10, 0.30), (24, 0.20)], seed=seed + 2)
    n_grain = tileable_fbm(RES, [(64, 0.45), (192, 0.55)], seed=seed + 3)

    # Normalize course heights to sum exactly to RES
    scale = RES / sum(course_heights)
    hs = [max(16, int(round(h * scale))) for h in course_heights]
    hs[-1] += RES - sum(hs)

    block_tint = np.zeros((RES, RES, 3), dtype=np.float32)
    block_h = np.ones((RES, RES), dtype=np.float32)
    mortar_mask = np.zeros((RES, RES), dtype=np.float32)

    y_cur = 0
    for ci, (ch, nc) in enumerate(zip(hs, cols_per_course)):
        y1 = y_cur + ch
        # Random block widths summing to RES
        raw_w = rng.uniform(0.75, 1.32, nc)
        ws = np.maximum(24, np.rint(raw_w / raw_w.sum() * RES).astype(np.int32))
        ws[-1] += RES - int(ws.sum())
        shift = int(rng.integers(0, RES))
        x_cur = 0
        for bi, bw in enumerate(ws):
            # Per-block mineral tint & relief depth
            t_r = rng.uniform(-1.0, 1.0)
            t_g = t_r * 0.85 + rng.uniform(-0.25, 0.25)
            t_b = t_r * 0.75 + rng.uniform(-0.25, 0.25)
            b_col = np.array([
                base_rgb[0] + t_r * var_rgb[0],
                base_rgb[1] + t_g * var_rgb[1],
                base_rgb[2] + t_b * var_rgb[2],
            ], dtype=np.float32)
            b_depth = rng.uniform(0.84, 1.00)

            xs = (np.arange(x_cur, x_cur + bw) + shift) % RES
            block_tint[y_cur:y1, xs, :] = b_col
            block_h[y_cur:y1, xs] = b_depth

            # Vertical joint + dressed chamfer along left/right edges
            for k in range(joint_px):
                w_m = 1.0 - (k / max(1, joint_px))
                lx = (x_cur + shift + k) % RES
                rx = (x_cur + shift + bw - 1 - k) % RES
                mortar_mask[y_cur:y1, lx] = np.maximum(mortar_mask[y_cur:y1, lx], w_m)
                mortar_mask[y_cur:y1, rx] = np.maximum(mortar_mask[y_cur:y1, rx], w_m)
            x_cur += bw

        # Horizontal joint + recessed pachilla thin flat chinking stone chips along course seams!
        for k in range(joint_px + 2):
            w_m = 1.0 - (k / max(1, joint_px + 2))
            ty = (y_cur + k) % RES
            by = (y1 - 1 - k) % RES
            mortar_mask[ty, :] = np.maximum(mortar_mask[ty, :], w_m)
            mortar_mask[by, :] = np.maximum(mortar_mask[by, :], w_m)
        # Insert tiny thin horizontal pachilla chinking stones recessed inside the horizontal joints
        n_pach = int(rng.integers(14, 24))
        for _ in range(n_pach):
            px0 = int(rng.integers(0, RES))
            pw_p = int(rng.integers(14, 38))
            p_xs = (np.arange(px0, px0 + pw_p)) % RES
            p_ys = (np.arange(y_cur - 2, y_cur + 3)) % RES
            mortar_mask[np.ix_(p_ys, p_xs)] *= 0.42
            block_h[np.ix_(p_ys, p_xs)] = 0.62
        y_cur = y1

    # Perturb mortar slightly with micro noise for hand-dressed stone irregularity
    mortar_s = np.clip(ndimage.gaussian_filter(mortar_mask, sigma=1.1, mode="wrap") + (n_micro - 0.5) * 0.14, 0.0, 1.0)
    mortar_deep = np.clip((mortar_s - 0.25) / 0.75, 0.0, 1.0)

    # Combine block face height + dressed pillowing + chiseled micro-texture
    height = block_h * (1.0 - 0.58 * mortar_deep) - 0.12 * mortar_s + (n_micro - 0.5) * 0.14 + (n_grain - 0.5) * 0.06
    height = np.clip(height, 0.0, 1.0)

    # Base albedo
    alb = block_tint * (0.86 + 0.22 * n_macro[:, :, None] + 0.10 * (n_grain[:, :, None] - 0.5))
    m_arr = np.array(mortar_rgb, dtype=np.float32)[None, None, :]
    alb = alb * (1.0 - 0.85 * mortar_deep[:, :, None]) + m_arr * (0.85 * mortar_deep[:, :, None])

    # Optional highland ochre/grey-green alpine lichen patches
    if lichen > 0.0:
        n_lich = tileable_fbm(RES, [(8, 0.45), (24, 0.35), (64, 0.20)], seed=seed + 77)
        l_m = np.clip((n_lich - 0.62) * 3.5, 0.0, 1.0) * lichen
        l_col = np.array([0.46, 0.48, 0.34], dtype=np.float32)[None, None, :]
        alb = alb * (1.0 - l_m[:, :, None]) + l_col * l_m[:, :, None]

    # Optional subterranean damp vertical seepage streaks & lime-salt efflorescence
    r_lo, r_hi = rough_range
    rough = r_lo + (r_hi - r_lo) * (0.55 * n_micro + 0.45 * mortar_deep)
    if damp_streaks > 0.0:
        streak = tileable_fbm(RES, [(12, 0.6), (32, 0.4)], seed=seed + 91)
        streak = ndimage.gaussian_filter(streak, sigma=(18.0, 2.0), mode="wrap")
        d_m = np.clip((streak - 0.54) * 3.8, 0.0, 1.0) * damp_streaks
        alb *= (1.0 - 0.34 * d_m[:, :, None])
        rough = rough * (1.0 - 0.28 * d_m) + 0.54 * (0.28 * d_m)
    if efflorescence > 0.0:
        eff = np.clip((mortar_s * n_macro - 0.28) * 3.2, 0.0, 1.0) * efflorescence
        alb = alb * (1.0 - eff[:, :, None]) + np.array([0.78, 0.76, 0.70], dtype=np.float32) * eff[:, :, None]

    return np.clip(alb, 0.02, 0.96), height, np.clip(rough, 0.03, 0.98)


def generate_portal_stone(is_black_limestone: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Black & White Portal finely dressed monumental masonry (subtle incised Chavín band + authentic mineral grain)."""
    seed = 40 if is_black_limestone else 30
    n_gran = tileable_fbm(RES, [(32, 0.30), (96, 0.35), (256, 0.35)], seed=seed)
    n_vein = tileable_fbm(RES, [(5, 0.50), (16, 0.30), (48, 0.20)], seed=seed + 5)
    n_pat = tileable_fbm(RES, [(8, 0.55), (24, 0.45)], seed=seed + 9)
    yy, xx = np.mgrid[0:RES, 0:RES]

    # Monumental precision-dressed ashlar joints (tall 256px courses with 512px staggered blocks)
    seam_y = np.minimum(yy % 256, 256 - (yy % 256))
    seam_x = np.minimum((xx + (yy // 256) * 256) % 512, 512 - ((xx + (yy // 256) * 256) % 512))
    seam = np.clip(1.0 - np.minimum(seam_x, seam_y) / 3.8, 0.0, 1.0)
    seam = ndimage.gaussian_filter(seam, sigma=0.9, mode="wrap")

    # Subtle hand-chiseled Chavín guilloche/scroll register ONLY along a narrow frieze band (18% of course height)
    # so the dominant visual read is crisp mineralogical stone contrast (white speckled granite vs dark carbonaceous limestone!)
    cy = (yy % 512) / 512.0
    cx = (xx % 256) / 256.0
    in_band = (cy > 0.42) & (cy < 0.58)
    s_wave = np.sin(cx * 2.0 * math.pi) * 0.042
    carve_line = (
        (np.abs(cy - 0.42) < 0.008)
        | (np.abs(cy - 0.58) < 0.008)
        | (in_band & (np.abs(cy - (0.50 + s_wave)) < 0.009))
        | (in_band & (np.abs(cy - (0.50 - s_wave)) < 0.009))
    ).astype(np.float32)
    # Natural stone erosion breaks up mathematical perfection
    carve = ndimage.gaussian_filter(carve_line, sigma=1.3, mode="wrap") * (0.55 + 0.45 * n_pat)

    if is_black_limestone:
        # Low-albedo carbonaceous black limestone (linear ~0.06-0.09 -> sRGB ~0.24-0.30) w/ fine calcite micro-veins & micro-polish
        vein_line = np.clip(1.0 - np.abs(n_vein - 0.50) * 44.0, 0.0, 1.0) ** 2.4 * 0.35
        base = np.array([0.235, 0.245, 0.262], dtype=np.float32)[None, None, :]
        alb = base * (0.86 + 0.24 * n_gran[:, :, None] + 0.08 * (n_pat[:, :, None] - 0.5)) + vein_line[:, :, None] * np.array([0.26, 0.26, 0.24], dtype=np.float32)
        alb = alb * (1.0 - 0.28 * carve[:, :, None]) + np.array([0.34, 0.33, 0.31], dtype=np.float32) * (0.28 * carve[:, :, None])
        alb *= (1.0 - 0.52 * seam[:, :, None])
        height = np.clip(0.84 - 0.24 * carve - 0.44 * seam + (n_gran - 0.5) * 0.05, 0.0, 1.0)
        rough = np.clip(0.35 + 0.11 * n_gran + 0.20 * carve + 0.22 * seam, 0.32, 0.80)
    else:
        # High-albedo speckled white/light-gray Cordillera Blanca granite (linear ~0.48-0.55 -> sRGB ~0.73-0.78)
        biotite = (n_gran < 0.15).astype(np.float32) * 0.36
        quartz = (n_gran > 0.84).astype(np.float32) * 0.08
        base = np.array([0.775, 0.755, 0.715], dtype=np.float32)[None, None, :]
        alb = base * (0.91 + 0.12 * n_vein[:, :, None] + 0.06 * n_pat[:, :, None]) - biotite[:, :, None] * 0.28 + quartz[:, :, None]
        alb *= (1.0 - 0.28 * carve[:, :, None] - 0.40 * seam[:, :, None])
        height = np.clip(0.86 - 0.24 * carve - 0.44 * seam + (n_gran - 0.5) * 0.07, 0.0, 1.0)
        rough = np.clip(0.65 + 0.12 * n_gran + 0.14 * carve + 0.12 * seam, 0.58, 0.88)

    return np.clip(alb, 0.02, 0.96), height, rough


def generate_circular_orthostat() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Authentic weathered Chavín champlevé granite orthostat frieze: sinuous intertwined feline-serpent scrolls & stepped frets."""
    n_gran = tileable_fbm(RES, [(24, 0.30), (80, 0.35), (220, 0.35)], seed=51)
    n_pat = tileable_fbm(RES, [(6, 0.55), (18, 0.45)], seed=52)
    yy, xx = np.mgrid[0:RES, 0:RES]
    u = xx / float(RES)
    v = yy / float(RES)

    # Recessed champlevé background mask (0 = proud flat stone surface, 1 = chiseled 2-4 mm recessed groove/background)
    groove = np.zeros((RES, RES), dtype=np.float32)

    # 1. Orthostat slab joints (2 monumental dressed slabs per repeat, upper/lower architectural cornice bands)
    slab_x = np.minimum(xx % 512, 512 - (xx % 512))
    slab_seam = np.clip(1.0 - slab_x / 5.0, 0.0, 1.0)
    # Upper & lower carved horizontal guilloche bands (Chavín Classic ribbon weave!)
    for yc in (0.11, 0.89):
        in_b = np.abs(v - yc) < 0.055
        groove = np.maximum(groove, (np.abs(np.abs(v - yc) - 0.055) < 0.008).astype(np.float32))
        w1 = np.sin(u * 12.0 * math.pi) * 0.032
        w2 = -w1
        # Double-bordered incised Chavín weave ribbons
        g_w = in_b & (
            (np.abs(np.abs(v - (yc + w1)) - 0.014) < 0.006)
            | (np.abs(np.abs(v - (yc + w2)) - 0.014) < 0.006)
        )
        groove = np.maximum(groove, g_w.astype(np.float32))

    # 2. Central relief register (v in [0.20, 0.80]): rhythmic Chavín sinuous feline-mouth & serpent-volute spiral medallions!
    # Using smooth polar/harmonic curves (zero boxy stick figures!) reminiscent of actual Circular Plaza granite reliefs
    panel_u = (u * 2.0) % 1.0  # [0..1] inside each 512px orthostat slab
    dx = (panel_u - 0.50) * 2.0
    dy = (v - 0.50) / 0.30
    r = np.hypot(dx * 1.08, dy * 1.02)
    th = np.arctan2(dy, dx)
    in_reg = (v > 0.20) & (v < 0.80) & (panel_u > 0.04) & (panel_u < 0.96)

    # Outer carved frame + recessed field around central Chavín feline-serpent emblem
    frame_g = ((np.abs(v - 0.20) < 0.008) | (np.abs(v - 0.80) < 0.008) | (np.abs(panel_u - 0.04) < 0.008) | (np.abs(panel_u - 0.96) < 0.008)).astype(np.float32)
    # Stylized Chavín agnatic feline-serpent spiral medallion: concentric undulating volutes + central eccentric eye + corner fangs
    undul = 0.08 * np.cos(4.0 * th) + 0.04 * np.sin(8.0 * th)
    volute_rings = (
        (np.abs(r - (0.78 + undul)) < 0.032)
        | (np.abs(r - (0.56 - 0.06 * np.cos(4.0 * th))) < 0.030)
        | (np.abs(r - 0.34) < 0.028)
        | (np.abs(r - 0.16) < 0.024)
    )
    # Four radial serpent-tongue scroll volutes emerging from the 4 cardinal points of the relief
    scroll_rays = (r > 0.34) & (r < 0.88) & (np.abs(np.sin(2.0 * th + 1.15 * r)) < 0.14)
    # Horizontal fanged mouth bar across lower third of medallion
    mouth_band = (np.abs(dy - 0.32) < 0.15) & (np.abs(dx) < 0.56)
    fang_teeth = mouth_band & ((np.abs(dy - 0.32) > 0.11) | (np.abs(np.sin(dx * 13.0)) < 0.18))
    # Subtle champlevé recessed background field outside the main relief body
    bg_recess = (in_reg & (r > 0.86)).astype(np.float32) * 0.45

    carve = np.clip(frame_g + slab_seam + bg_recess + (in_reg & (volute_rings | scroll_rays | fang_teeth)).astype(np.float32), 0.0, 1.0)
    # Weather the carved edges with granite micro-grain so it reads as 2,900-year-old dressed Andean stone!
    carve_s = ndimage.gaussian_filter(carve, sigma=1.8, mode="wrap") * (0.74 + 0.26 * n_pat)

    biotite = (n_gran < 0.14).astype(np.float32) * 0.22
    base = np.array([0.755, 0.722, 0.658], dtype=np.float32)[None, None, :]
    alb = base * (0.87 + 0.16 * n_pat[:, :, None] + 0.08 * (n_gran[:, :, None] - 0.5)) - biotite[:, :, None]
    # Deep 2-4 mm champlevé groove cavity darkening (warm umber dust in incised channels)
    alb = alb * (1.0 - 0.44 * carve_s[:, :, None]) + np.array([0.24, 0.21, 0.17], dtype=np.float32) * (0.30 * carve_s[:, :, None])
    height = np.clip(0.86 - 0.54 * carve_s + (n_gran - 0.5) * 0.09, 0.0, 1.0)
    rough = np.clip(0.68 + 0.13 * n_gran + 0.18 * carve_s, 0.62, 0.92)
    return np.clip(alb, 0.02, 0.96), height, rough


def generate_lanzon_monolith() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4.53 m Lanzón Great Image champlevé carved white granite prism (deep 2-4 mm V-cut relief for raking oracle-duct light!)."""
    n_gran = tileable_fbm(RES, [(20, 0.30), (72, 0.35), (220, 0.35)], seed=88)
    n_pat = tileable_fbm(RES, [(5, 0.55), (14, 0.45)], seed=89)
    yy, xx = np.mgrid[0:RES, 0:RES]
    u = xx / float(RES)
    v = yy / float(RES)

    # Combine crisp mathematical Chavín curves + PIL relief bands for deeply sculpted stone champlevé!
    mask_im = Image.new("L", (RES, RES), 0)
    dr = ImageDraw.Draw(mask_im)
    cx = RES // 2

    # 1. Upper Intertwined Serpent-Hair Crown (v in 0.05..0.33): thick double-outline flowing serpent coils
    for row in range(4):
        y0 = 56 + row * 68
        for x in range(28, RES - 28, 108):
            dr.arc([x, y0, x + 102, y0 + 72], 185, 355, fill=245, width=14)
            dr.arc([x + 14, y0 + 12, x + 88, y0 + 60], 185, 355, fill=0, width=6)  # proud interior ridge!
            dr.arc([x + 54, y0 + 18, x + 156, y0 + 90], 5, 175, fill=240, width=13)
            dr.ellipse([x + 36, y0 + 20, x + 66, y0 + 46], outline=245, width=7)

    # 2. Sweeping Heavy Chavín Serpent-Brow & Upturned Eccentric Feline Eyes (v in 0.34..0.49)
    dr.line([(90, 348), (cx - 48, 384), (cx + 48, 384), (RES - 90, 348)], fill=255, width=18)
    dr.line([(104, 366), (cx - 44, 400), (cx + 44, 400), (RES - 104, 366)], fill=225, width=8)
    for sign in (-1, 1):
        ex = cx + sign * 176
        # Double-banded carved eye socket (Chavín Classic outline relief)
        dr.rounded_rectangle([ex - 98, 392, ex + 98, 488], radius=38, outline=255, width=15)
        dr.rounded_rectangle([ex - 80, 408, ex + 80, 472], radius=26, outline=220, width=6)
        # Eccentric upturned iris locked to upper eyelid
        dr.ellipse([ex - 40, 398, ex + 40, 452], fill=245)
        dr.ellipse([ex - 18, 404, ex + 18, 434], fill=25)
        # Sweeping cheek serpent-volutes curling outward
        dr.arc([ex + sign * 96 - 68, 420, ex + sign * 96 + 68, 565], 0, 320, fill=240, width=12)

    # 3. Broad Flared Feline Nose + Nostril Volutes (v in 0.46..0.57)
    dr.polygon([(cx - 46, 468), (cx + 46, 468), (cx + 88, 562), (cx - 88, 562)], outline=255, width=14)
    dr.ellipse([cx - 66, 514, cx - 18, 554], outline=245, width=10)
    dr.ellipse([cx + 18, 514, cx + 66, 554], outline=245, width=10)

    # 4. Iconic Upturned Snarling Mouth & Massive Overlapping Canine Fangs (v in 0.57..0.75)
    # Upturned U-curve mouth corners (classic Lanzón grimace!)
    dr.rounded_rectangle([cx - 295, 578, cx + 295, 708], radius=64, outline=255, width=16)
    dr.rounded_rectangle([cx - 275, 596, cx + 275, 690], radius=50, outline=220, width=6)
    dr.line([(cx - 268, 643), (cx + 268, 643)], fill=255, width=9)
    for tx in range(-180, 185, 60):
        dr.rectangle([cx + tx - 22, 598, cx + tx + 22, 688], outline=235, width=7)
    # Protruding carved corner fangs extending past lower lip!
    for sign in (-1, 1):
        fx = cx + sign * 204
        dr.polygon([(fx - 30, 588), (fx + 30, 588), (fx + sign * 12, 756)], outline=255, width=12)

    # 5. Pectoral Guilloche Collar & Interlocking Lower Tunic Feline Scrolls (v in 0.76..0.97)
    for y_l in (776, 842):
        dr.line([(60, y_l), (RES - 60, y_l)], fill=250, width=14)
    for x in range(96, RES - 96, 92):
        dr.rounded_rectangle([x, 790, x + 66, 828], radius=14, outline=235, width=7)
    for x in range(74, RES - 74, 128):
        dr.arc([x, 862, x + 112, 970], 0, 360, fill=240, width=12)
        dr.ellipse([x + 32, 892, x + 80, 940], outline=225, width=7)

    # Add subtle vertical corner-chamfer relief flanking left/right edges of the 4.53m prism
    edge_frame = ((u < 0.04) | (u > 0.96)).astype(np.float32) * 0.65
    carve = np.clip(np.asarray(mask_im, dtype=np.float32) / 255.0 + edge_frame, 0.0, 1.0)
    # Multi-scale V-cut groove profile: sharp inner valley + softly beveled stone shoulder for dramatic grazing-light catching!
    carve_sharp = ndimage.gaussian_filter(carve, sigma=1.1, mode="wrap")
    carve_broad = ndimage.gaussian_filter(carve, sigma=3.2, mode="wrap")
    carve_h = np.clip(0.65 * carve_sharp + 0.35 * carve_broad, 0.0, 1.0) * (0.80 + 0.20 * n_pat)

    # High-albedo pale dusty grey-buff granite (`lanzon_photo.jpg`) with whisper-fine weathered champlevé grooves + damp lower patina!
    biotite = (n_gran < 0.14).astype(np.float32) * 0.18
    # Photo-grounded vertical damp mineral darkening on the lower third of the in-situ stela!
    damp_lower = np.clip((v - 0.62) / 0.38, 0.0, 1.0) ** 1.3 * (0.65 + 0.35 * n_pat)
    base = np.array([0.745, 0.720, 0.668], dtype=np.float32)[None, None, :]
    alb = base * (0.88 + 0.14 * n_pat[:, :, None] + 0.08 * (n_gran[:, :, None] - 0.5)) - biotite[:, :, None]
    # Subtle authentic 2-4 mm incised stone darkening (not loud cartoon black ink!) so grazing light sculpts via normals!
    alb = alb * (1.0 - 0.26 * carve_h[:, :, None]) + np.array([0.36, 0.33, 0.28], dtype=np.float32) * (0.14 * carve_h[:, :, None])
    alb *= (1.0 - 0.34 * damp_lower[:, :, None])
    height = np.clip(0.86 - 0.52 * carve_h + (n_gran - 0.5) * 0.09, 0.0, 1.0)
    rough = np.clip(0.62 + 0.14 * n_gran + 0.18 * carve_h - 0.08 * damp_lower, 0.52, 0.90)
    return np.clip(alb, 0.02, 0.96), height, rough


def generate_canal_water() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flowing subterranean Rocas Canal water (laminar directional current ripples, ultra-glossy R=0.04..0.06)."""
    n1 = tileable_fbm(RES, [(6, 0.45), (18, 0.35), (48, 0.20)], seed=101)
    n2 = tileable_fbm(RES, [(12, 0.50), (36, 0.50)], seed=102)
    # Anisotropic flow stretch along X
    rip = ndimage.gaussian_filter(n1, sigma=(2.0, 10.0), mode="wrap") * 0.65 + ndimage.gaussian_filter(n2, sigma=(1.5, 6.0), mode="wrap") * 0.35
    alb = np.zeros((RES, RES, 3), dtype=np.float32)
    alb[:, :, 0] = 0.08 + 0.06 * rip
    alb[:, :, 1] = 0.19 + 0.10 * rip
    alb[:, :, 2] = 0.24 + 0.11 * rip
    rough = np.clip(0.04 + 0.02 * rip, 0.035, 0.065)
    return alb, rip, rough


def generate_empirical_turf(hex_base: str, soil_rgb: tuple[float, float, float], flagstone_peek: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical bare-earth + short highland turf shader calibrated to Esri Z17 & CyArk LiDAR PSD beta."""
    r0 = int(hex_base[1:3], 16) / 255.0
    g0 = int(hex_base[3:5], 16) / 255.0
    b0 = int(hex_base[5:7], 16) / 255.0
    turf_col = np.array([r0, g0, b0], dtype=np.float32)[None, None, :]
    soil_col = np.array(soil_rgb, dtype=np.float32)[None, None, :]

    n_macro = tileable_fbm(RES, [(4, 0.45), (12, 0.35), (32, 0.20)], seed=seed)
    n_med = tileable_fbm(RES, [(24, 0.45), (72, 0.55)], seed=seed + 1)
    n_fine = tileable_fbm(RES, [(128, 0.50), (320, 0.50)], seed=seed + 2)

    # Organic turf-to-earth mottling (zero brick-bond periodicity!)
    t_mask = np.clip((n_macro * 0.65 + n_med * 0.35 - 0.22) * 1.85, 0.15, 0.96)
    alb = (soil_col * (1.0 - t_mask[:, :, None]) + turf_col * t_mask[:, :, None]) * (0.86 + 0.26 * n_fine[:, :, None])
    height = np.clip(0.45 + 0.30 * (n_macro - 0.5) + 0.22 * (n_med - 0.5) + 0.16 * (n_fine - 0.5), 0.0, 1.0)
    rough = np.clip(0.89 + 0.08 * n_fine, 0.85, 0.97)

    # Optional scattered weathered sandstone flagstone peeks (Circular Plaza beta=1.39 high-freq stone signature!)
    if flagstone_peek > 0.0:
        n_st = tileable_fbm(RES, [(10, 0.55), (28, 0.45)], seed=seed + 9)
        st_m = np.clip((n_st - (0.72 - 0.15 * flagstone_peek)) * 9.0, 0.0, 1.0) * flagstone_peek
        st_col = np.array([0.64, 0.59, 0.49], dtype=np.float32)[None, None, :]
        alb = alb * (1.0 - st_m[:, :, None]) + st_col * st_m[:, :, None]
        height = np.clip(height * (1.0 - 0.4 * st_m) + 0.68 * (0.4 * st_m), 0.0, 1.0)
        rough = rough * (1.0 - 0.15 * st_m) + 0.80 * (0.15 * st_m)
    return np.clip(alb, 0.02, 0.96), height, rough


def generate_compacted_terrace_fill() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elevated temple summit & terrace compacted clay-gravel earth fill + irregular weathered stone capping (ZERO vertical wall bricks!)."""
    n_m = tileable_fbm(RES, [(5, 0.45), (16, 0.35), (48, 0.20)], seed=141)
    n_g = tileable_fbm(RES, [(36, 0.45), (112, 0.35), (256, 0.20)], seed=142)
    n_p = tileable_fbm(RES, [(12, 0.60), (36, 0.40)], seed=143)

    # Compacted Andean ochre-buff earth/clay + scattered flat irregular capping stones + subtle dry highland moss
    clay = np.array([0.48, 0.435, 0.355], dtype=np.float32)[None, None, :]
    gravel = np.array([0.56, 0.525, 0.455], dtype=np.float32)[None, None, :]
    moss = np.array([0.41, 0.43, 0.30], dtype=np.float32)[None, None, :]

    stone_patch = np.clip((n_p - 0.56) * 5.0, 0.0, 1.0) * 0.65
    moss_patch = np.clip((n_m - 0.64) * 3.8, 0.0, 1.0) * 0.40
    alb = clay * (1.0 - stone_patch[:, :, None]) + gravel * stone_patch[:, :, None]
    alb = alb * (1.0 - moss_patch[:, :, None]) + moss * moss_patch[:, :, None]
    alb *= (0.86 + 0.26 * n_g[:, :, None])
    height = np.clip(0.50 + 0.24 * (n_m - 0.5) + 0.22 * stone_patch + 0.14 * (n_g - 0.5), 0.0, 1.0)
    rough = np.clip(0.87 + 0.09 * n_g - 0.04 * stone_patch, 0.82, 0.97)
    return np.clip(alb, 0.02, 0.96), height, rough


def generate_valley_earth() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-altitude Conchucos terraced earth, dry mountain turf & river gravel."""
    n_m = tileable_fbm(RES, [(6, 0.45), (18, 0.30), (54, 0.25)], seed=111)
    n_f = tileable_fbm(RES, [(48, 0.45), (160, 0.55)], seed=112)
    grass_mask = np.clip((n_m - 0.42) * 2.6, 0.0, 1.0)
    soil = np.array([0.36, 0.31, 0.23], dtype=np.float32)[None, None, :]
    turf = np.array([0.31, 0.36, 0.22], dtype=np.float32)[None, None, :]
    alb = (soil * (1.0 - grass_mask[:, :, None]) + turf * grass_mask[:, :, None]) * (0.84 + 0.30 * n_f[:, :, None])
    height = np.clip(0.50 + 0.32 * (n_m - 0.5) + 0.22 * (n_f - 0.5), 0.0, 1.0)
    rough = np.clip(0.90 + 0.07 * n_f, 0.88, 0.98)
    return np.clip(alb, 0.02, 0.96), height, rough


def main() -> None:
    t0 = time.perf_counter()
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = {}

    specs: list[tuple[str, str, float, tuple[np.ndarray, np.ndarray, np.ndarray], float]] = [
        # 1. Signature Chavín alternating thick-and-thin ashlar courses (e.g. 92, 34, 88, 30, 96, 32, 92, 34 px!)
        (
            "chavin_ashlar_warm",
            "periodic_module",
            0.32,
            build_coursed_ashlar(
                [92, 32, 88, 30, 96, 34, 90, 32, 92, 30, 88, 34],
                [5, 8, 5, 9, 5, 8, 6, 9, 5, 8, 6, 9],
                (0.51, 0.465, 0.395),
                (0.075, 0.068, 0.055),
                (0.20, 0.18, 0.15),
                (0.82, 0.93),
                joint_px=5,
                lichen=0.35,
                seed=11,
            ),
            4.8,
        ),
        # 2. Darker basal retaining masonry
        (
            "chavin_ashlar_dark",
            "periodic_module",
            0.34,
            build_coursed_ashlar(
                [108, 42, 102, 38, 110, 40, 104, 42],
                [5, 7, 5, 8, 5, 7, 6, 8],
                (0.32, 0.30, 0.275),
                (0.060, 0.055, 0.050),
                (0.13, 0.12, 0.11),
                (0.84, 0.94),
                joint_px=6,
                lichen=0.22,
                seed=21,
            ),
            5.2,
        ),
        # 3. South Black & White Portal pale granite
        ("chavin_white_granite", "periodic_module", 0.35, generate_portal_stone(False), 4.2),
        # 4. North Black & White Portal dark limestone
        ("chavin_black_limestone", "periodic_module", 0.35, generate_portal_stone(True), 4.2),
        # 5. Sunken Circular Plaza & Plaza Mayor yellow-buff sandstone flagstones
        (
            "chavin_plaza_sandstone",
            "periodic_module",
            0.26,
            build_coursed_ashlar(
                [128, 128, 128, 128, 128, 128, 128, 128],
                [6, 6, 6, 6, 6, 6, 6, 6],
                (0.685, 0.625, 0.505),
                (0.065, 0.058, 0.048),
                (0.32, 0.28, 0.22),
                (0.78, 0.89),
                joint_px=5,
                lichen=0.08,
                seed=55,
            ),
            3.6,
        ),
        # 6. Circular Plaza carved processional feline & San Pedro orthostat frieze
        ("chavin_circular_orthostat", "scroll_slice", 0.31, generate_circular_orthostat(), 5.5),
        # 7. Damp subterranean corbelled gallery masonry (pale dusty rough-hewn Andean blocks matching `lanzon_photo.jpg`!)
        (
            "chavin_gallery_stone",
            "periodic_module",
            0.52,
            build_coursed_ashlar(
                [84, 46, 98, 52, 76, 44, 92, 54, 88, 48],
                [5, 7, 4, 6, 6, 8, 5, 7, 5, 6],
                (0.54, 0.515, 0.465),
                (0.085, 0.078, 0.068),
                (0.18, 0.165, 0.145),
                (0.82, 0.94),
                joint_px=7,
                damp_streaks=0.55,
                efflorescence=0.52,
                seed=71,
            ),
            6.5,
        ),
        # 8. Subterranean gallery worn stone floor slabs
        (
            "chavin_gallery_floor",
            "periodic_module",
            0.45,
            build_coursed_ashlar(
                [146, 146, 146, 146, 146, 146, 148],
                [5, 6, 5, 6, 5, 6, 5],
                (0.28, 0.265, 0.238),
                (0.055, 0.050, 0.045),
                (0.10, 0.09, 0.08),
                (0.76, 0.88),
                joint_px=6,
                damp_streaks=0.45,
                seed=79,
            ),
            4.2,
        ),
        # 9. 4.53 m Lanzón Great Image relief-carved pale granite monolith
        ("chavin_lanzon_granite", "singleton_axial", 0.28, generate_lanzon_monolith(), 6.8),
        # 10. Acoustic duct / shaft dark stone lining
        (
            "chavin_duct_stone",
            "periodic_module",
            0.60,
            build_coursed_ashlar(
                [128, 128, 128, 128, 128, 128, 128, 128],
                [6, 6, 6, 6, 6, 6, 6, 6],
                (0.23, 0.218, 0.202),
                (0.045, 0.042, 0.038),
                (0.08, 0.075, 0.07),
                (0.80, 0.90),
                joint_px=6,
                damp_streaks=0.40,
                seed=95,
            ),
            4.5,
        ),
        # 11. Rocas drainage canal water (ultra-glossy R=0.04..0.06 -> ΔR >= 0.78!)
        ("chavin_canal_water", "periodic_module", 0.25, generate_canal_water(), 2.2),
        # 12. Mosna-Wacheqsa Andean valley earth & turf
        ("chavin_valley_earth", "periodic_module", 0.12, generate_valley_earth(), 3.2),
        # 13. Empirical Plaza Mayor sunken court & apron turf (#61703d, 1.06 deg eastward grade, sigZ=1.7cm)
        ("chavin_plaza_mayor_turf", "periodic_module", 0.09, generate_empirical_turf("#61703d", (0.36, 0.33, 0.24), 0.08, seed=131), 2.8),
        # 14. Empirical Circular Plaza turf + weathered flagstone peeks (#696246, 0.36 deg grade, PSD beta=1.39)
        ("chavin_circular_plaza_turf", "periodic_module", 0.14, generate_empirical_turf("#696246", (0.43, 0.39, 0.30), 0.52, seed=135), 3.4),
        # 15. Elevated temple roof & terrace compacted clay-gravel earth fill (eliminates wall-brick stamping on horizontal decks!)
        ("chavin_terrace_compacted_fill", "periodic_module", 0.14, generate_compacted_terrace_fill(), 3.6),
    ]

    for slot, card, uv_scale, (alb, hgt, rgh), n_str in specs:
        paths = save_pbr_set(slot, alb, hgt, rgh, norm_strength=n_str)
        manifest[slot] = {
            **paths,
            "cardinality": card,
            "uv_scale_tiles_per_m": uv_scale,
            "rough_mean": round(float(rgh.mean()), 3),
            "rough_min": round(float(rgh.min()), 3),
            "rough_max": round(float(rgh.max()), 3),
        }
        print(f"  [{slot:26s}] card={card:15s} R_mean={rgh.mean():.3f} [{rgh.min():.2f}..{rgh.max():.2f}]")

    man_path = TEX_DIR / "texture_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Emit 5x3 visual QA contact sheet (each tile shows Left 65% Albedo | Right 35% Normal Map!)
    tw, th, bh = 380, 260, 28
    cols, rows = 5, 3
    sheet = Image.new("RGB", (cols * tw, rows * (th + bh)), (16, 19, 24))
    dr = ImageDraw.Draw(sheet)
    for idx, (slot, info) in enumerate(manifest.items()):
        r, c = divmod(idx, cols)
        x0, y0 = c * tw, r * (th + bh)
        im_a = Image.open(info["albedo"]).convert("RGB").resize((th, th), Image.Resampling.LANCZOS)
        im_n = Image.open(info["normal"]).convert("RGB").resize((th, th), Image.Resampling.LANCZOS)
        sheet.paste(im_a.crop((0, 0, 248, th)), (x0, y0 + bh))
        sheet.paste(im_n.crop((0, 0, tw - 248, th)), (x0 + 248, y0 + bh))
        dr.rectangle([x0, y0, x0 + tw, y0 + bh], fill=(24, 28, 36))
        dr.text((x0 + 8, y0 + 8), f"{slot} (R={info['rough_mean']:.2f})", fill=(235, 240, 248))
        dr.line([(x0 + 248, y0 + bh), (x0 + 248, y0 + bh + th)], fill=(255, 210, 90), width=1)
        dr.rectangle([x0, y0, x0 + tw - 1, y0 + th + bh - 1], outline=(70, 82, 98), width=1)
    sheet_path = QA_DIR / "chavin_texture_sheet.png"
    sheet.save(sheet_path)
    print(f"[Textures Done] Saved 12 PBR sets + {man_path} + {sheet_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
