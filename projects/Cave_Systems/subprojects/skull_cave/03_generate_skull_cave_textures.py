"""Step 3 (Skull Cave — Lava Beds National Monument, CA):
Domain-Warped Organic 1024x1024 OpenPBR Volcanic & Subterranean Ice Texture Suite (`03_generate_skull_cave_textures.py`).

Uses periodic 2D domain-warped multi-octave fBm + warped fracture ridges (zero straight-edged
Voronoi polygons or periodic sine stripes!) grounded in `blueprints/skull_material_craft_spec.json`
and Waters, Donnelly-Nolan & Rogers (1990, USGS Bulletin 1673):
  1. `skull_surface_basalt`        — Weathered Modoc pahoehoe/aa volcanic crust, jagged cooling fissures & sage dust
  2. `skull_vesicular_vault`       — Charcoal-iron porous vesicular basalt with dense gas vesicles & rough spall relief
  3. `skull_breakdown_talus`       — Jagged roof-collapse basalt blocks with uneven fracture faces
  4. `skull_dripstone_lining`      — Organic molten-lava flow glaze, irregular vertical drip ribs & lavacicle relief
  5. `skull_red_tuff_breccia`      — Schonchin pyroclastic oxidized iron-red tuff, lapilli grit & irregular scoria clasts
  6. `skull_perennial_ice`         — Subterranean cold-trap glacial ice with fine jagged stress veins & red-silt wash
  7. `skull_seepage_ice_glaze`     — Frozen winter seepage sheets encasing red pyroclastic slides
  8. `skull_cascade_volcano_ridge` — Schonchin Butte volcanic cinder slopes & distant Cascade ridge

Emits:
  - `textures/<slot>_{albedo,normal,rough}.png`
  - `textures/texture_manifest.json`
  - `qa_audit/skull_texture_sheet.png`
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

SUB_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/skull_cave")
TEX_DIR = SUB_ROOT / "textures"
QA_DIR = SUB_ROOT / "qa_audit"
RES = 1024


def tileable_fbm(res: int, octaves: list[tuple[int, float]], seed: int = 1) -> np.ndarray:
    """Strictly periodic 2D multi-octave value noise."""
    rng = np.random.default_rng(seed)
    out = np.zeros((res, res), dtype=np.float32)
    w_sum = 0.0
    yy, xx = np.mgrid[0:res, 0:res]
    for freq, amp in octaves:
        f = max(2, int(freq))
        grid = rng.uniform(0.0, 1.0, (f, f)).astype(np.float32)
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
        val = (grid[y0, x0] * (1.0 - sx) + grid[y0, x1] * sx) * (1.0 - sy) + (
            grid[y1, x0] * (1.0 - sx) + grid[y1, x1] * sx
        ) * sy
        out += val * amp
        w_sum += amp
    return (out / max(1e-6, w_sum)).astype(np.float32)


def warp_periodic(field: np.ndarray, dx_norm: np.ndarray, dy_norm: np.ndarray, amp_px: float) -> np.ndarray:
    """Domain-warp a periodic 2D array by (dx_norm, dy_norm) in [-0.5, +0.5] * amp_px."""
    res = field.shape[0]
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    sx = (xx + (dx_norm - 0.5) * amp_px) % res
    sy = (yy + (dy_norm - 0.5) * amp_px) % res
    return ndimage.map_coordinates(field, [sy, sx], order=1, mode="grid-wrap").astype(np.float32)


def ridged_fractures(res: int, octaves: list[tuple[int, float]], seed: int = 10, sharpness: float = 3.2) -> np.ndarray:
    """Organic jagged rock/ice crack network via domain-warped ridged multifractal."""
    wx = tileable_fbm(res, [(6, 0.55), (16, 0.30), (36, 0.15)], seed=seed + 100)
    wy = tileable_fbm(res, [(6, 0.55), (16, 0.30), (36, 0.15)], seed=seed + 200)
    base = tileable_fbm(res, octaves, seed=seed)
    warped = warp_periodic(base, wx, wy, amp_px=res * 0.08)
    ridge = 1.0 - np.abs(2.0 * warped - 1.0)
    return np.clip(ridge ** sharpness, 0.0, 1.0).astype(np.float32)


def height_to_normal(height: np.ndarray, strength: float = 5.0) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -gx
    ny = gy
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([(nx * inv * 0.5 + 0.5), (ny * inv * 0.5 + 0.5), (nz * inv * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_pbr(slot: str, albedo_f: np.ndarray, height_f: np.ndarray, rough_f: np.ndarray, n_str: float = 5.5) -> dict[str, Any]:
    a_u8 = np.clip(albedo_f * 255.0, 0, 255).astype(np.uint8)
    n_u8 = height_to_normal(height_f, strength=n_str)
    r_u8 = np.clip(rough_f * 255.0, 0, 255).astype(np.uint8)
    p_a = TEX_DIR / f"{slot}_albedo.png"
    p_n = TEX_DIR / f"{slot}_normal.png"
    p_r = TEX_DIR / f"{slot}_rough.png"
    Image.fromarray(a_u8, "RGB").save(p_a)
    Image.fromarray(n_u8, "RGB").save(p_n)
    Image.fromarray(r_u8, "L").save(p_r)
    return {
        "albedo": str(p_a),
        "normal": str(p_n),
        "rough": str(p_r),
        "rough_mean": round(float(rough_f.mean()), 3),
        "rough_min": round(float(rough_f.min()), 3),
        "rough_max": round(float(rough_f.max()), 3),
    }


def make_surface_basalt() -> dict[str, Any]:
    wx = tileable_fbm(RES, [(5, 0.6), (14, 0.4)], seed=111)
    wy = tileable_fbm(RES, [(5, 0.6), (14, 0.4)], seed=112)
    f_macro = warp_periodic(tileable_fbm(RES, [(4, 0.45), (10, 0.35), (24, 0.20)], seed=101), wx, wy, 56.0)
    f_micro = tileable_fbm(RES, [(32, 0.40), (64, 0.35), (128, 0.25)], seed=102)
    crack_hi = ridged_fractures(RES, [(8, 0.55), (20, 0.30), (48, 0.15)], seed=103, sharpness=6.5)
    dust = np.clip((f_macro - 0.48) * 2.1, 0.0, 1.0)
    lichen = np.clip((tileable_fbm(RES, [(12, 0.5), (36, 0.5)], seed=104) - 0.68) * 3.5, 0.0, 0.35)
    base = np.zeros((RES, RES, 3), dtype=np.float32)
    base[..., 0] = 0.25 + 0.15 * f_macro + 0.07 * f_micro + 0.12 * dust + 0.05 * lichen
    base[..., 1] = 0.22 + 0.13 * f_macro + 0.06 * f_micro + 0.09 * dust + 0.08 * lichen
    base[..., 2] = 0.19 + 0.10 * f_macro + 0.05 * f_micro + 0.05 * dust + 0.02 * lichen
    base *= (1.0 - 0.52 * crack_hi[..., None])
    h = np.clip(0.50 * f_macro + 0.32 * f_micro - 0.38 * crack_hi, 0.0, 1.0)
    r = np.clip(0.86 + 0.07 * f_micro + 0.04 * dust, 0.82, 0.96)
    return save_pbr("skull_surface_basalt", base, h, r, n_str=6.5)


def make_vesicular_vault() -> dict[str, Any]:
    wx = tileable_fbm(RES, [(6, 0.6), (18, 0.4)], seed=211)
    wy = tileable_fbm(RES, [(6, 0.6), (18, 0.4)], seed=212)
    f_macro = warp_periodic(tileable_fbm(RES, [(5, 0.45), (14, 0.35), (36, 0.20)], seed=201), wx, wy, 48.0)
    f_pores = tileable_fbm(RES, [(48, 0.45), (96, 0.35), (192, 0.20)], seed=202)
    vesicles = np.clip((0.37 - f_pores) / 0.37, 0.0, 1.0) ** 1.8
    fissure = ridged_fractures(RES, [(10, 0.55), (28, 0.45)], seed=203, sharpness=7.0)
    # Dark charcoal-iron vesicular basalt with subtle warm mineral flecks
    base = np.zeros((RES, RES, 3), dtype=np.float32)
    base[..., 0] = 0.14 + 0.11 * f_macro + 0.05 * f_pores
    base[..., 1] = 0.13 + 0.095 * f_macro + 0.04 * f_pores
    base[..., 2] = 0.125 + 0.088 * f_macro + 0.038 * f_pores
    base *= (1.0 - 0.58 * vesicles[..., None] - 0.48 * fissure[..., None])
    h = np.clip(0.48 * f_macro + 0.24 * f_pores - 0.46 * vesicles - 0.34 * fissure, 0.0, 1.0)
    r = np.clip(0.82 + 0.09 * vesicles + 0.05 * f_macro, 0.78, 0.95)
    return save_pbr("skull_vesicular_vault", base, h, r, n_str=8.0)


def make_breakdown_talus() -> dict[str, Any]:
    wx = tileable_fbm(RES, [(6, 0.55), (16, 0.45)], seed=311)
    wy = tileable_fbm(RES, [(6, 0.55), (16, 0.45)], seed=312)
    f_block = warp_periodic(tileable_fbm(RES, [(8, 0.50), (20, 0.30), (48, 0.20)], seed=301), wx, wy, 64.0)
    f_micro = tileable_fbm(RES, [(32, 0.45), (96, 0.35), (192, 0.20)], seed=303)
    crack_a = ridged_fractures(RES, [(6, 0.6), (18, 0.4)], seed=304, sharpness=5.5)
    crack_b = ridged_fractures(RES, [(14, 0.55), (36, 0.45)], seed=305, sharpness=6.5)
    seams = np.maximum(crack_a, 0.7 * crack_b)
    # Fractured basalt slabs with dusty tan spall edges
    base = np.zeros((RES, RES, 3), dtype=np.float32)
    base[..., 0] = 0.19 + 0.14 * f_block + 0.06 * f_micro
    base[..., 1] = 0.175 + 0.12 * f_block + 0.055 * f_micro
    base[..., 2] = 0.165 + 0.105 * f_block + 0.05 * f_micro
    base *= (1.0 - 0.60 * seams[..., None])
    h = np.clip(0.52 * f_block + 0.28 * f_micro - 0.42 * seams, 0.0, 1.0)
    r = np.clip(0.81 + 0.09 * f_micro + 0.05 * seams, 0.77, 0.94)
    return save_pbr("skull_breakdown_talus", base, h, r, n_str=8.5)


def make_dripstone_lining() -> dict[str, Any]:
    # Anisotropic vertically-stretched molten lava drips (ZERO periodic sine stripes!)
    f_raw = tileable_fbm(RES, [(12, 0.40), (28, 0.35), (64, 0.25)], seed=401)
    # Stretch vertically by filtering heavily along Y and lightly along X
    f_drip = ndimage.gaussian_filter(f_raw, sigma=(18.0, 1.6), mode="wrap")
    wx = tileable_fbm(RES, [(4, 0.6), (12, 0.4)], seed=402)
    wy = tileable_fbm(RES, [(4, 0.6), (12, 0.4)], seed=403)
    f_drip = warp_periodic(f_drip, wx, wy, 38.0)
    f_fine = tileable_fbm(RES, [(48, 0.5), (128, 0.5)], seed=404)
    f_norm = (f_drip - f_drip.min()) / max(1e-5, f_drip.max() - f_drip.min())
    base = np.zeros((RES, RES, 3), dtype=np.float32)
    base[..., 0] = 0.13 + 0.14 * f_norm + 0.03 * f_fine
    base[..., 1] = 0.11 + 0.11 * f_norm + 0.025 * f_fine
    base[..., 2] = 0.105 + 0.10 * f_norm + 0.022 * f_fine
    h = np.clip(0.68 * f_norm + 0.22 * f_fine, 0.0, 1.0)
    r = np.clip(0.42 + 0.22 * (1.0 - f_norm) + 0.08 * f_fine, 0.40, 0.68)
    return save_pbr("skull_dripstone_lining", base, h, r, n_str=7.5)


def make_red_tuff_breccia() -> dict[str, Any]:
    wx = tileable_fbm(RES, [(8, 0.6), (24, 0.4)], seed=511)
    wy = tileable_fbm(RES, [(8, 0.6), (24, 0.4)], seed=512)
    f_macro = warp_periodic(tileable_fbm(RES, [(6, 0.45), (16, 0.35), (40, 0.20)], seed=501), wx, wy, 42.0)
    f_grit = tileable_fbm(RES, [(48, 0.45), (128, 0.35), (256, 0.20)], seed=502)
    f_clast = warp_periodic(tileable_fbm(RES, [(20, 0.5), (48, 0.5)], seed=503), wx, wy, 22.0)
    is_clast = np.clip((f_clast - 0.67) * 5.0, 0.0, 1.0)
    base = np.zeros((RES, RES, 3), dtype=np.float32)
    base[..., 0] = 0.42 + 0.20 * f_macro + 0.09 * f_grit
    base[..., 1] = 0.18 + 0.10 * f_macro + 0.05 * f_grit
    base[..., 2] = 0.12 + 0.06 * f_macro + 0.03 * f_grit
    # Irregular dark scoria clasts & cinders embedded in oxidized iron-red tuff
    dark_scoria = np.array([0.14, 0.09, 0.08], dtype=np.float32)
    base = base * (1.0 - 0.72 * is_clast[..., None]) + dark_scoria * (0.72 * is_clast[..., None])
    h = np.clip(0.44 * f_macro + 0.34 * f_grit + 0.24 * is_clast, 0.0, 1.0)
    r = np.clip(0.88 + 0.07 * f_grit, 0.85, 0.96)
    return save_pbr("skull_red_tuff_breccia", base, h, r, n_str=7.5)


def make_perennial_ice() -> dict[str, Any]:
    # Deep glacial blue-gray subterranean ice with subtle organic stress veins + washed-in red silt
    wx = tileable_fbm(RES, [(5, 0.6), (14, 0.4)], seed=611)
    wy = tileable_fbm(RES, [(5, 0.6), (14, 0.4)], seed=612)
    f_depth = warp_periodic(tileable_fbm(RES, [(3, 0.50), (10, 0.30), (24, 0.20)], seed=601), wx, wy, 52.0)
    f_silt = warp_periodic(tileable_fbm(RES, [(4, 0.55), (12, 0.30), (32, 0.15)], seed=602), wx, wy, 60.0)
    # Fine hairline organic thermal stress fractures (NOT thick polygons!)
    vein1 = ridged_fractures(RES, [(6, 0.6), (18, 0.4)], seed=603, sharpness=14.0)
    vein2 = ridged_fractures(RES, [(12, 0.5), (32, 0.5)], seed=604, sharpness=18.0)
    veins = np.clip(vein1 * 0.75 + vein2 * 0.45, 0.0, 1.0)
    silt_mask = np.clip((f_silt - 0.60) * 2.2, 0.0, 0.34)
    base = np.zeros((RES, RES, 3), dtype=np.float32)
    base[..., 0] = 0.42 + 0.18 * f_depth + 0.32 * veins
    base[..., 1] = 0.62 + 0.17 * f_depth + 0.26 * veins
    base[..., 2] = 0.72 + 0.16 * f_depth + 0.22 * veins
    silt_col = np.array([0.48, 0.28, 0.20], dtype=np.float32)
    base = base * (1.0 - silt_mask[..., None]) + silt_col * silt_mask[..., None]
    h = np.clip(0.70 + 0.08 * f_depth - 0.18 * veins, 0.0, 1.0)
    r = np.clip(0.055 + 0.040 * veins + 0.060 * silt_mask, 0.05, 0.13)
    return save_pbr("skull_perennial_ice", base, h, r, n_str=1.8)


def make_seepage_ice_glaze() -> dict[str, Any]:
    wx = tileable_fbm(RES, [(6, 0.6), (16, 0.4)], seed=711)
    wy = tileable_fbm(RES, [(6, 0.6), (16, 0.4)], seed=712)
    f_flow = tileable_fbm(RES, [(6, 0.5), (18, 0.35), (48, 0.15)], seed=701)
    f_flow = warp_periodic(ndimage.gaussian_filter(f_flow, sigma=(10.0, 2.0), mode="wrap"), wx, wy, 36.0)
    f_grit = tileable_fbm(RES, [(48, 0.5), (128, 0.5)], seed=702)
    ice_sheet = np.clip((f_flow - 0.40) * 2.6, 0.0, 1.0)
    red_under = np.stack([0.44 + 0.10 * f_grit, 0.20 + 0.05 * f_grit, 0.14 + 0.03 * f_grit], axis=-1)
    ice_over = np.stack([0.68 + 0.10 * f_flow, 0.82 + 0.08 * f_flow, 0.89 + 0.06 * f_flow], axis=-1)
    base = red_under * (1.0 - ice_sheet[..., None]) + ice_over * ice_sheet[..., None]
    h = np.clip(0.45 * f_flow + 0.25 * f_grit * (1.0 - ice_sheet) + 0.32 * ice_sheet, 0.0, 1.0)
    r = np.clip(0.86 * (1.0 - ice_sheet) + 0.09 * ice_sheet, 0.08, 0.88)
    return save_pbr("skull_seepage_ice_glaze", base, h, r, n_str=4.5)


def make_cascade_volcano_ridge() -> dict[str, Any]:
    f_macro = tileable_fbm(RES, [(4, 0.5), (12, 0.3), (32, 0.2)], seed=801)
    f_fine = tileable_fbm(RES, [(48, 0.5), (128, 0.5)], seed=802)
    yy = np.linspace(0.0, 1.0, RES, dtype=np.float32)[:, None]
    base = np.zeros((RES, RES, 3), dtype=np.float32)
    base[..., 0] = 0.33 + 0.14 * f_macro + 0.06 * yy
    base[..., 1] = 0.32 + 0.12 * f_macro + 0.05 * yy
    base[..., 2] = 0.27 + 0.10 * f_macro + 0.07 * yy
    h = np.clip(0.55 * f_macro + 0.45 * f_fine, 0.0, 1.0)
    r = np.clip(0.90 + 0.06 * f_fine, 0.86, 0.97)
    return save_pbr("skull_cascade_volcano_ridge", base, h, r, n_str=3.5)


def main() -> None:
    t0 = time.perf_counter()
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("skull_surface_basalt", make_surface_basalt),
        ("skull_vesicular_vault", make_vesicular_vault),
        ("skull_breakdown_talus", make_breakdown_talus),
        ("skull_dripstone_lining", make_dripstone_lining),
        ("skull_red_tuff_breccia", make_red_tuff_breccia),
        ("skull_perennial_ice", make_perennial_ice),
        ("skull_seepage_ice_glaze", make_seepage_ice_glaze),
        ("skull_cascade_volcano_ridge", make_cascade_volcano_ridge),
    ]
    manifest: dict[str, Any] = {}
    for name, fn in builders:
        manifest[name] = fn()
        print(f"  [Tex v2] {name:28s} rough={manifest[name]['rough_mean']:.3f} [{manifest[name]['rough_min']:.2f}..{manifest[name]['rough_max']:.2f}]")
    (TEX_DIR / "texture_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    tw, th = 420, 240
    cols, rows = 4, 2
    sheet = Image.new("RGB", (cols * tw, rows * th), (16, 18, 22))
    dr = ImageDraw.Draw(sheet)
    for idx, (name, info) in enumerate(manifest.items()):
        r_i, c_i = divmod(idx, cols)
        x0, y0 = c_i * tw, r_i * th
        im_a = Image.open(info["albedo"]).resize((tw // 2 - 4, th - 30), Image.Resampling.BILINEAR)
        im_n = Image.open(info["normal"]).resize((tw // 2 - 4, th - 30), Image.Resampling.BILINEAR)
        sheet.paste(im_a, (x0 + 2, y0 + 2))
        sheet.paste(im_n, (x0 + tw // 2 + 2, y0 + 2))
        dr.rectangle([x0, y0 + th - 26, x0 + tw, y0 + th], fill=(22, 26, 32))
        dr.text((x0 + 8, y0 + th - 20), f"{name}  (R={info['rough_mean']:.2f})", fill=(235, 240, 248))
    qa_png = QA_DIR / "skull_texture_sheet.png"
    sheet.save(qa_png)
    print(f"[Saved v2] {qa_png} in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
